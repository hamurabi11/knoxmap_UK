"""An English back garden's things (late 1980s - early 1990s), rendered at the game's camera
(street_objects.py's), as its sheets are.

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b -P garden_objects.py -- [slot ...]
    python street_sheet.py garden_uk_01          (the sheet and its depth picture)
    python garden_objects.py --preview           (the Knoxmap venv's Python: pictures on garden grass
                                                  and on paving, asset_creator/build/preview/garden/)

garden_uk_01, 8 columns, 6 rows (slot: name - what; a multi-square thing's pieces: its square (x, y)
within the whole; "front" the side its face, door or hatch is on):
  0 rotary_airer            a rotary washing line ("whirligig"), open: a galvanised pole 1.8 m, a hub,
                            four aluminium arms out to the square's corners rising 10 degrees, four
                            stays from a collar on the pole up to them, grey plastic lines in five
                            concentric squares square to the grid, sagging a little (the outer one
                            0.95 m a side: 1.8 m in life, cut to the widest a sprite allows)
  1 rotary_airer_washing    the same, washing pegged on: a white sheet (north side, behind the pole), a
                            blue shirt (east), a tea towel and a pillowcase (south, in front)
  2 compost_bin             the "Dalek": a dark green plastic cone, 0.8 m across at the foot,
                            0.55 at the top, three shallow ribs, a raised lid rim, the lid and its
                            handle; the shovel-out hatch at its foot faces south-east; 0.98 m
  3 water_butt              a green 200 litre butt (Harcostar-like: tapering out a little, two shallow
                            ribs, a black lid) on its own black stand of four legs, 0.35 m; the tap
                            just above the stand, at watering-can height, facing south-east; 1.24 m
  4 dustbin                 a galvanised steel dustbin, dulled and streaked, three rolled hoops,
                            domed lid with its handle, side handles east and west; 0.80 m
  5 conifer_blue            a blue-grey dwarf conifer (Chamaecyparis 'Ellwoodii'), a narrow cone 1.2 m
  6 conifer_golden          a golden dwarf conifer (Thuja 'Aurea Nana'), yellow-green, an egg 1.0 m
                            tall, 0.66 across, a darker greener core and foot; both in the ground
  7 empty
  8-11  wheelie_bin_grey_S, _E, _N, _W     a 240 litre two-wheeled wheelie bin, square to the grid,
 12-15  wheelie_bin_green_S, _E, _N, _W    its front (lid lip, a painted white house number) facing
                            S, E, N, W; the handle bar above the lid's back edge, the hinge, the
                            wheels at the bottom back corners. Charcoal body, grey lid; or all green.
 16-21  a prop washing line along x, built of pieces one square each, the line along the squares'
        middles, the props' feet to the south (the camera side), the washing facing south:
 16 washing_line_EW_post_W        the west post, the line leaving it east
 17 washing_line_EW_prop_washing  a middle square, the wooden prop at its middle, a shirt and a tea
                                  towel pegged either side of it
 18 washing_line_EW_post_E        the east post
 19 washing_line_EW_prop          a middle square with the prop, bare
 20 washing_line_EW_line          a middle square of line alone (sagging a little), bare
 21 washing_line_EW_line_washing  the same with a sheet pegged on
        Any number of middles in a row between the two posts (the line meets every square's edge at
        the same height): post_W, prop_washing, post_E is the usual 3-square line; post_W,
        line_washing, prop, line, post_E a 5-square one.
 22 rabbit_run_EW_00        a triangular rabbit run, 2 x 1 squares (1.8 m long, 0.9 wide, 0.65 high),
 23 rabbit_run_EW_10        its ridge along x: west (0, 0), east (1, 0); timber frame, a grey wire mesh
                            (see-through) on the slopes and the west end, the east end and the
                            slopes' east quarter boarded (its shelter)
 24-29  the washing line along y, its props' feet and washing to the east: 24 washing_line_NS_post_N,
        25 _prop_washing, 26 washing_line_NS_post_S, 27 _prop, 28 _line, 29 _line_washing
 30 rabbit_run_NS_00        the run along y: north (0, 0), south (0, 1) (the boarded end south)
 31 rabbit_run_NS_01
 32-39  hutch_S_00, hutch_S_10, hutch_E_00, hutch_E_01, hutch_N_00, hutch_N_10, hutch_W_00, hutch_W_01
        a two-compartment rabbit hutch on legs, 1.5 m long, its front S, E, N or W: along x for S
        and N (west (0, 0), east (1, 0)), along y for E and W (north (0, 0), south (0, 1)); the
        wire-mesh run at the west/north end, the solid sleeping door at the east/south end; red-cedar
        stained boards, a green mineral felt roof sloping to the back with fascia, barge boards and
        battens down it as the garden shed's (garden_structures.py)
 40-47  coal_bunker_S_00, _S_10, _E_00, _E_01, _N_00, _N_10, _W_00, _W_01
        a precast concrete coal bunker, 1.3 m long (corner posts and slotted planks, grey with
        aggregate, green-black staining low down), a one-piece lid sloping to the front, the
        shovel-out hatch at the front's foot (a galvanised slide) with coal dust round it; front S,
        E, N or W, the squares as the hutch's

Multi-square things are built whole, then each square's piece cut out (street_objects.piece(), as the
trolley shelter); the y ones are the x ones reflected in the x = y diagonal (and the N and W fronts
those reflected across the thing), which keeps the sides the camera sees. After the renders,
harden_cuts() makes each piece's pixels on a cut opaque (or as see-through as the surface just
inside), so pieces side by side join without a faint line (car_park_objects hides its cuts under
capping bars instead). Sizes as the real ones, cut to fit a square where they are bigger.
"""
from __future__ import annotations

import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHEET = "garden_uk_01"


# --- preview (ordinary Python: numpy, PIL) -------------------------------------------------------
def preview() -> int:
    """Each sprite on a garden-grass square and on a paving flag, and the multi-square pieces put
    together in two back gardens, at 1x and 3x: build/preview/garden/."""
    import json
    from PIL import Image
    sys.path.insert(0, os.path.join(ROOT, "Tile_creator", "src"))
    import floor_tiles as F
    from sheet_paths import sheet_file

    rdir = os.path.join(ROOT, "renders", SHEET)
    out = os.path.join(ROOT, "build", "preview", "garden")
    os.makedirs(out, exist_ok=True)
    slots = json.load(open(os.path.join(rdir, "manifest.json")))["slots"]
    tiles = {}
    for e in slots:
        p = os.path.join(rdir, f"{e['slot']:02d}_{e['name']}.png")
        if os.path.exists(p):
            tiles[e["name"]] = Image.open(p).convert("RGBA")
    grass = Image.fromarray(F.sheet_tile(sheet_file("blends_natural_uk_01.png"), 16), "RGBA")   # medium grass
    paving = Image.fromarray(F.sheet_tile(sheet_file("blends_street_uk_01.png"), 0), "RGBA")    # flags

    def save(img, name):
        img.save(os.path.join(out, name + ".png"))
        img.resize((img.width * 3, img.height * 3), Image.NEAREST).save(os.path.join(out, name + "_x3.png"))

    # Every slot alone on its square, 8 to a row (empty slots left empty), on grass and on paving.
    n = max(e["slot"] for e in slots) + 1
    names = {e["slot"]: e["name"] for e in slots}
    for fname, floor in (("sprites_grass", grass), ("sprites_paving", paving)):
        sheet = Image.new("RGBA", (8 * 128, -(-n // 8) * 256), (40, 40, 40, 255))
        for i in range(n):
            if names.get(i) not in tiles:
                continue
            cell = Image.new("RGBA", (128, 256), (0, 0, 0, 0))
            cell.alpha_composite(floor)
            cell.alpha_composite(tiles[names[i]])
            sheet.alpha_composite(cell, ((i % 8) * 128, (i // 8) * 256))
        save(sheet, fname)

    def scene(things, n_x, n_y, name, paved=()):
        """things {(x, y): sprite name} over grass n_x x n_y squares (`paved` squares flags), drawn
        back to front as the game draws a map."""
        ox = (n_y - 1) * 64
        img = Image.new("RGBA", ((n_x + n_y) * 64, (n_x + n_y) * 32 + 192), (40, 40, 40, 255))
        cells = sorted(((x, y) for x in range(n_x) for y in range(n_y)), key=lambda p: (p[0] + p[1], p[0]))
        for x, y in cells:
            img.alpha_composite(paving if (x, y) in paved else grass, ((x - y) * 64 + ox, (x + y) * 32))
        for x, y in cells:
            if (x, y) in things and things[(x, y)] in tiles:
                img.alpha_composite(tiles[things[(x, y)]], ((x - y) * 64 + ox, (x + y) * 32))
        save(img, name)

    # A back garden, the x-running pieces: a 5-square washing line, the patio (flags) along the
    # south with the bins and the bunker on it.
    L = "washing_line_EW_"
    scene({(1, 1): L + "post_W", (2, 1): L + "line_washing", (3, 1): L + "prop_washing", (4, 1): L + "line",
           (5, 1): L + "post_E",
           (7, 0): "hutch_N_00", (8, 0): "hutch_N_10", (7, 2): "hutch_S_00", (8, 2): "hutch_S_10",
           (7, 4): "rabbit_run_EW_00", (8, 4): "rabbit_run_EW_10",
           (2, 3): "rotary_airer", (4, 4): "rotary_airer_washing", (0, 0): "conifer_blue", (0, 3): "conifer_golden",
           (9, 1): "compost_bin", (9, 4): "water_butt",
           (0, 6): "dustbin", (1, 6): "wheelie_bin_grey_S", (2, 6): "wheelie_bin_green_S", (3, 7): "wheelie_bin_grey_E",
           (5, 6): "coal_bunker_S_00", (6, 6): "coal_bunker_S_10", (8, 7): "coal_bunker_N_00", (9, 7): "coal_bunker_N_10"},
          10, 8, "garden_EW", paved={(x, y) for x in range(10) for y in (6, 7)})
    # The y-running pieces: a bare 4-square line, hutches facing E and W, the run, the bunker each way.
    L = "washing_line_NS_"
    scene({(1, 0): L + "post_N", (1, 1): L + "prop", (1, 2): L + "line_washing", (1, 3): L + "post_S",
           (3, 4): L + "post_N", (3, 5): L + "prop_washing", (3, 6): L + "post_S",
           (3, 0): "hutch_E_00", (3, 1): "hutch_E_01", (5, 0): "hutch_W_00", (5, 1): "hutch_W_01",
           (5, 4): "rabbit_run_NS_00", (5, 5): "rabbit_run_NS_01",
           (8, 1): "coal_bunker_E_00", (8, 2): "coal_bunker_E_01", (8, 4): "coal_bunker_W_00", (8, 5): "coal_bunker_W_01",
           (9, 0): "wheelie_bin_grey_W", (9, 7): "wheelie_bin_green_N", (7, 7): "dustbin", (6, 7): "compost_bin",
           (0, 6): "conifer_golden", (0, 7): "conifer_blue", (7, 0): "water_butt"},
          10, 8, "garden_NS", paved={(x, y) for x in (8, 9) for y in range(8)})
    print("wrote", out)
    return 0


if __name__ == "__main__" and "--preview" in sys.argv:
    sys.exit(preview())

import bpy  # noqa: E402

sys.path.insert(0, HERE)
import street_objects as so  # noqa: E402

GALV = (148, 152, 148)              # galvanised steel, dulled
GALV_DARK = (112, 116, 112)
ALU = (184, 188, 190)               # the airer's arms
LINE = (180, 182, 178)              # grey plastic-coated line (the prop line's)
ROTARY_LINE = (145, 147, 143)       # the airer's lines: duller, 70% opaque (no white web)
RUBBER = (28, 28, 30)
DALEK = (84, 104, 87)               # the Dalek: dark green polythene (lit ~85-105, shade ~55-68)
DALEK_RIM = (110, 128, 112)           # its lid rim and rib tops, where the light catches
BUTT_GREEN = (50, 96, 56)           # a water butt's green
BIN_BODY = (62, 64, 66)             # wheelie bin: charcoal body...
BIN_LID = (126, 130, 130)           # ...grey lid
BIN_GREEN = (51, 113, 67)
POST_WOOD = (116, 96, 72)           # a weathered washing-line post
PROP_WOOD = (170, 142, 102)         # the prop: a pale peeled pole
HUTCH_WOOD = (150, 88, 54)          # red-cedar stain, as the shed's (garden_structures.STAIN)
HUTCH_TRIM = (118, 66, 40)          # its trims: a second coat, darker (STAIN_TRIM)
FELT = (82, 98, 78)                 # green mineral felt (FELT_GREEN)
RUN_WOOD = (164, 124, 78)           # treated (tanalised) timber, orange-brown
WIRE = (134, 136, 132)              # galvanised welded mesh, dull
HUTCH_WIRE = (146, 148, 144)
INSIDE = (58, 44, 32)               # a hutch's dark inside, straw
CONCRETE = (146, 144, 138)          # precast concrete, weathered
CONCRETE_JOINT = (106, 104, 98)
CONCRETE_STAIN = (70, 86, 60)       # algae and soot low down
COAL = (26, 26, 28)
WHITE_CLOTH = (238, 238, 232)
SHIRT_BLUE = (142, 172, 212)


# --- helpers -------------------------------------------------------------------------------------
def _fill_clear(px):
    """The transparent texels given the opaque ones' mean colour (alpha left 0): a cut-out is
    sampled linearly, and black there drew a dark fringe round every garment and spray."""
    solid = px[..., 3] > 0
    if solid.any():
        px[~solid, :3] = px[solid, :3].mean(axis=0)


def _clamp_edges(m):
    """The material's pictures clamped at their edges (not repeated): a garment's hem sampled
    its shoulders' row and drew a faint streak under it."""
    for nd in m.node_tree.nodes:
        if nd.type == "TEX_IMAGE":
            nd.extension = "EXTEND"
    return m


def picture(name, rows, palette):
    """A small picture from rows of characters (one a pixel, top row first), '.' transparent: a
    garment's or a number's shape, cut out on its quad."""
    h, w = len(rows), len(rows[0])
    px = np.zeros((h, w, 4), np.float32)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != ".":
                px[r, c] = so.lin(palette[ch])
    _fill_clear(px)
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    img.pixels = px[::-1].ravel()
    return img


def cutout(name, rows, palette, grime=0.03):
    img = picture(name, rows, palette)
    return _clamp_edges(so.material(f"cl_{name}", image=img, alpha=img, grime=grime))


def smudge(name, colour, w, h, strength, seed):
    """A soft, uneven stain (alpha up to `strength`, fading out to the edges): coal dust."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    yy, xx = yy / h, xx / w
    r = np.hypot((xx - 0.5) * 2, (yy - 0.5) * 2)
    a = np.clip(1.15 - r, 0, 1) * strength * rng.uniform(0.6, 1.0, (h, w))
    px = np.zeros((h, w, 4), np.float32)
    px[..., :3] = so.lin(colour)[:3]
    px[..., 3] = a
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    img.pixels = px[::-1].ravel()
    return _clamp_edges(so.material(name, image=img, alpha=img, interp="Linear", grime=0.0))


SHEET_ROWS = ["wwvwwwwvwwwwwvwwwvww",               # a sheet: white, a few folds' shade
              "wwvwwwwvwwwwwvwwwvww",
              "wwvwwwwwvwwwwvwwwwvw",
              "wwvwwwwwvwwwwwvwwwvw",
              "wwwvwwwwvwwwwwvwwwvw",
              "wwwvwwwwvwwwwwvwwwvw",
              "wwwvwwwwwvwwwwvwwwww",
              "wwwvwwwwwvwwwwvwwwww",
              "wwwwvwwwwvwwwwwvwwww",
              "vvvvvvvvvvvvvvvvvvvv"]
SHIRT_ROWS = ["bbbbbbcbbbbbb",                       # a shirt pegged by its shoulders, sleeves hanging
              "bbbbbbdbbbbbb",
              "bb.bbbdbbb.bb",
              "bb.bbbdbbb.bb",
              "bb.bbbdbbb.bb",
              "bb.bbbdbbb.bb",
              "kk.bbbdbbb.kk",
              "...bbbdbbb...",
              "...bbbbbbb...",
              "...bbbbbbb...",
              "....bbbbb...."]
TOWEL_ROWS = ["wwwwwww",                             # a tea towel: white, a red stripe at each end
              "rrrrrrr",
              "wwwwwww",
              "wwwwwww",
              "wwwwwww",
              "wwwwwww",
              "rrrrrrr",
              "wwwwwww"]
PILLOW_ROWS = ["pppppp",                             # a pillowcase: pale yellow
               "pppppp",
               "pppppp",
               "pppppp",
               "qqqqqq"]
NUMBER_ROWS = ["www.www",                            # a house number painted on a bin: 27
               "..w...w",
               "www..w.",
               "w....w.",
               "www..w."]
CLOTH_PAL = {"w": WHITE_CLOTH, "v": (208, 210, 206), "b": SHIRT_BLUE, "d": (118, 148, 190), "c": (236, 238, 240),
             "k": (120, 150, 192), "r": (184, 40, 44), "p": (236, 226, 168), "q": (214, 202, 146)}


def _see_through(m, see):
    """A material made `see` see-through (what is behind it shows), as car_park_objects'."""
    nt = m.node_tree
    out = next(nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL")
    shader = out.inputs["Surface"].links[0].from_socket
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 1 - see
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(shader, mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


def spin(deg):
    """Every part turned `deg` about the square's middle (so.turn() at any angle: 45 turns a front
    built south to the south-east, towards the camera)."""
    from mathutils import Matrix
    m = (Matrix.Translation((0.5, -0.5, 0)) @ Matrix.Rotation(math.radians(deg), 4, "Z")
         @ Matrix.Translation((-0.5, 0.5, 0)))
    bpy.context.view_layer.update()
    for o in so.PARTS:
        o.matrix_world = m @ o.matrix_world
    bpy.context.view_layer.update()


def _frame(d):
    """Two unit vectors square to d (map metres): one horizontal, one 'up'."""
    d = np.array(d, float) / np.linalg.norm(d)
    side = np.cross(d, (0, 0, 1.0))
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array((1.0, 0, 0))
    return side, np.cross(side, d)


def tube(p0, p1, r, mat, sides=8):
    """A round rod from p0 to p1 (map metres, any direction), capped."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    side, up = _frame(p1 - p0)
    pts = []
    for p in (p0, p1):
        for k in range(sides):
            t = 2 * math.pi * k / sides
            pts.append(tuple(p + r * (math.cos(t) * side + math.sin(t) * up)))
    mid = tuple((p0 + p1) / 2)
    faces = [so._outward(pts, [k, (k + 1) % sides, sides + (k + 1) % sides, sides + k], mid) for k in range(sides)]
    faces.append(so._outward(pts, list(range(sides)), mid))
    faces.append(so._outward(pts, list(range(sides, 2 * sides)), mid))
    return so._mesh(pts, faces, [[(0, 0)] * len(f) for f in faces], mat, "tube")


def beam(p0, p1, t, mat, t2=None):
    """A square-section timber (or line) t x t2 from p0 to p1 (map metres, any direction)."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    side, up = _frame(p1 - p0)
    t2 = t if t2 is None else t2
    return so.slab(tuple(p0 - side * t / 2 - up * t2 / 2), tuple(p1 - p0), tuple(side * t), tuple(up * t2), mat)


def sagging(p0, p1, sag, t, mat, n=4):
    """A line from p0 to p1 sagging `sag` at its middle, in n straight runs."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    pts = [p0 + (p1 - p0) * s - (0, 0, sag * 4 * s * (1 - s)) for s in np.linspace(0, 1, n + 1)]
    for a, b in zip(pts, pts[1:]):
        beam(a, b, t, mat)


def lathe(cx, cy, profile, mat, sides=14, jitter=0.0, seed=0):
    """A solid of revolution about (cx, cy): profile [(z, r)] bottom to top (a last r of 0: a
    point), each vertex's radius jittered by `jitter` (a plant's uneven outline)."""
    rng = random.Random(seed)
    pts, rings = [], []
    for z, r in profile:
        ring = []
        for k in range(sides if r > 0 else 1):
            t = 2 * math.pi * (k + 0.5 * (len(rings) % 2)) / sides
            rr = r * (1 + jitter * rng.uniform(-1, 1))
            ring.append(len(pts))
            pts.append((cx + rr * math.cos(t), cy + rr * math.sin(t), z))
        rings.append(ring)
    faces = []
    for (z0, _), (z1, _), a, b in zip(profile, profile[1:], rings, rings[1:]):
        inside = (cx, cy, (z0 + z1) / 2)
        for k in range(sides):
            if len(b) == 1:
                f = [a[k], a[(k + 1) % sides], b[0]]
            else:
                f = [a[k], a[(k + 1) % sides], b[(k + 1) % sides], b[k]]
            faces.append(so._outward(pts, f, inside))
    faces.append(so._outward(pts, rings[0], (cx, cy, profile[0][0] + 1)))
    if len(rings[-1]) > 1:
        faces.append(so._outward(pts, rings[-1], (cx, cy, profile[-1][0] - 1)))
    return so._mesh(pts, faces, [[(0, 0)] * len(f) for f in faces], mat, "lathe")


def prism(P, a0, a1, b0, b1, z0, za0, za1, mat):
    """A box across a (a0..a1) and along b (b0..b1) whose top slopes from za0 (at a0) to za1 (at
    a1), from z0 up; P maps (a, b, z) to the map."""
    c = [(a0, z0), (a1, z0), (a1, za1), (a0, za0)]
    pts = [P(a, b, z) for b in (b0, b1) for a, z in c]
    centre = P((a0 + a1) / 2, (b0 + b1) / 2, (z0 + min(za0, za1)) / 2)
    quads = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    faces = [so._outward(pts, f, centre) for f in quads]
    return so._mesh(pts, faces, [[(0, 0), (1, 0), (1, 1), (0, 1)] for _ in faces], mat, "prism")


# --- patterns (node builders, as street_objects'; positions in real metres) ---------------------
def _pos(n, nt):
    """The point's x, y (Blender) and its height in real metres."""
    geo = n.new("ShaderNodeNewGeometry")
    sep = n.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs[0])
    z = n.new("ShaderNodeMath")
    z.operation = "DIVIDE"
    z.inputs[1].default_value = so.SQUASH
    nt.links.new(sep.outputs["Z"], z.inputs[0])
    return sep, z.outputs[0]


def _noise(n, nt, scale, stretch=(1.0, 1.0, 1.0), detail=2.0):
    """Noise over the object's (world) coordinates, stretched per axis (a streak: small z)."""
    tc = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = stretch
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = detail
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    return nz.outputs["Fac"]


def _range(n, nt, v, lo, hi, flo=0.3, fhi=0.7):
    r = n.new("ShaderNodeMapRange")
    nt.links.new(v, r.inputs["Value"])
    r.inputs["From Min"].default_value = flo
    r.inputs["From Max"].default_value = fhi
    r.inputs["To Min"].default_value = lo
    r.inputs["To Max"].default_value = hi
    return r.outputs[0]


def _mix(n, nt, fac, c1, c2, blend="MIX"):
    m = n.new("ShaderNodeMixRGB")
    m.blend_type = blend
    if isinstance(fac, (int, float)):
        m.inputs["Fac"].default_value = fac
    else:
        nt.links.new(fac, m.inputs["Fac"])
    for s, c in (("Color1", c1), ("Color2", c2)):
        if isinstance(c, tuple):
            m.inputs[s].default_value = so.lin(c)
        else:
            nt.links.new(c, m.inputs[s])
    return m.outputs["Color"]


def _scale(n, nt, col, f):
    g = n.new("ShaderNodeCombineXYZ")
    for i in range(3):
        nt.links.new(f, g.inputs[i])
    return _mix(n, nt, 1.0, col, g.outputs[0], "MULTIPLY")


def courses(base, joint, pitch, width):
    """A pattern: horizontal joints `width` deep every `pitch` metres up (real metres): shiplap."""
    def build(nt):
        n = nt.nodes
        _sep, z = _pos(n, nt)
        div = n.new("ShaderNodeMath")
        div.operation = "DIVIDE"
        div.inputs[1].default_value = pitch
        nt.links.new(z, div.inputs[0])
        fr = n.new("ShaderNodeMath")
        fr.operation = "FRACT"
        nt.links.new(div.outputs[0], fr.inputs[0])
        lt = n.new("ShaderNodeMath")
        lt.operation = "LESS_THAN"
        lt.inputs[1].default_value = width / pitch
        nt.links.new(fr.outputs[0], lt.inputs[0])
        return _mix(n, nt, lt.outputs[0], base, joint)
    return build


def concrete(base, joint=None, pitch=0.16, stain=CONCRETE_STAIN, stain_h=0.22):
    """Precast concrete: fine aggregate specks, planks' joints every `pitch` up (joint None: none),
    green-black staining up from the ground to about stain_h, blotchy."""
    def build(nt):
        n = nt.nodes
        _sep, z = _pos(n, nt)
        col = n.new("ShaderNodeRGB")
        col.outputs[0].default_value = so.lin(base)
        c = col.outputs[0]
        if joint is not None:
            div = n.new("ShaderNodeMath")
            div.operation = "DIVIDE"
            div.inputs[1].default_value = pitch
            nt.links.new(z, div.inputs[0])
            fr = n.new("ShaderNodeMath")
            fr.operation = "FRACT"
            nt.links.new(div.outputs[0], fr.inputs[0])
            lt = n.new("ShaderNodeMath")
            lt.operation = "LESS_THAN"
            lt.inputs[1].default_value = 0.014 / pitch
            nt.links.new(fr.outputs[0], lt.inputs[0])
            c = _mix(n, nt, lt.outputs[0], c, joint)
        c = _scale(n, nt, c, _range(n, nt, _noise(n, nt, 150.0, detail=0.0), 0.84, 1.10, 0.35, 0.65))   # aggregate
        c = _scale(n, nt, c, _range(n, nt, _noise(n, nt, 4.0), 0.92, 1.05))                             # blotches
        low = n.new("ShaderNodeMapRange")                                       # 1 at the ground, 0 at stain_h
        nt.links.new(z, low.inputs["Value"])
        low.inputs["From Min"].default_value = 0.0
        low.inputs["From Max"].default_value = stain_h
        low.inputs["To Min"].default_value = 0.85
        low.inputs["To Max"].default_value = 0.0
        blot = _range(n, nt, _noise(n, nt, 9.0, (1.0, 1.0, 0.4)), 0.3, 1.2)
        fac = n.new("ShaderNodeMath")
        fac.operation = "MULTIPLY"
        fac.use_clamp = True
        nt.links.new(low.outputs[0], fac.inputs[0])
        nt.links.new(blot, fac.inputs[1])
        return _mix(n, nt, fac.outputs[0], c, stain)
    return build


def felt(colour):
    """Mineral felt: fine granules, faint blotches (garden_structures.p_felt, without its lap)."""
    def build(nt):
        n = nt.nodes
        c = n.new("ShaderNodeRGB")
        c.outputs[0].default_value = so.lin(colour)
        f = _scale(n, nt, c.outputs[0], _range(n, nt, _noise(n, nt, 90.0, detail=0.0), 0.82, 1.14, 0.35, 0.65))
        return _scale(n, nt, f, _range(n, nt, _noise(n, nt, 2.5), 0.90, 1.06))
    return build


def streaked(base, dark):
    """Weathered metal: vertical darker streaks (noise stretched up the object)."""
    def build(nt):
        n = nt.nodes
        fac = _range(n, nt, _noise(n, nt, 14.0, (1.0, 1.0, 0.12)), 0.0, 0.8, 0.45, 0.62)
        return _mix(n, nt, fac, base, dark)
    return build


def speckle(dark, light, scale=34.0):
    """A pattern: two colours in small patches over the object (a conifer's dense foliage)."""
    def build(nt):
        n = nt.nodes
        return _mix(n, nt, _range(n, nt, _noise(n, nt, scale, detail=3.0), 0.0, 1.0, 0.40, 0.62), dark, light)
    return build


def wire_mesh(name, colour, cu, cv, see=0.78, bar=0.16):
    """Welded wire mesh: wires `bar` of a cell wide in a cu x cv grid on the face's UVs, the holes
    `see` see-through (a grey haze over the grass behind)."""
    m = so.material(name, colour, grime=0.04)
    nt = m.node_tree
    n = nt.nodes
    out = next(nd for nd in n if nd.type == "OUTPUT_MATERIAL")
    shader = out.inputs["Surface"].links[0].from_socket
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["UV"], sep.inputs[0])
    ink = None
    for comp, count in (("X", cu), ("Y", cv)):
        mul = n.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = count
        nt.links.new(sep.outputs[comp], mul.inputs[0])
        fr = n.new("ShaderNodeMath")
        fr.operation = "FRACT"
        nt.links.new(mul.outputs[0], fr.inputs[0])
        lt = n.new("ShaderNodeMath")
        lt.operation = "LESS_THAN"
        lt.inputs[1].default_value = bar
        nt.links.new(fr.outputs[0], lt.inputs[0])
        if ink is None:
            ink = lt.outputs[0]
        else:
            mx = n.new("ShaderNodeMath")
            mx.operation = "MAXIMUM"
            nt.links.new(ink, mx.inputs[0])
            nt.links.new(lt.outputs[0], mx.inputs[1])
            ink = mx.outputs[0]
    fac = n.new("ShaderNodeMapRange")                      # opacity: the holes 1 - see, the wires 0.9
    fac.inputs["To Min"].default_value = 1 - see
    fac.inputs["To Max"].default_value = 0.9
    nt.links.new(ink, fac.inputs["Value"])
    clear = n.new("ShaderNodeBsdfTransparent")
    mix = n.new("ShaderNodeMixShader")
    nt.links.new(fac.outputs[0], mix.inputs["Fac"])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(shader, mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def runner(run, front=None):
    """P (a, b, z) -> map point and V (a, b, z) -> map vector: a across (0..1, the front at a's
    far side), b along the run. Along y (NS) a is x, along x (EW) a is y - a reflection in the
    x = y diagonal, which keeps the sides the camera sees; a front N (along x) or W (along y)
    reflects a across the thing (a -> 1 - a)."""
    ns = run == "NS"
    flip = front in ("N", "W")

    def P(a, b, z=0.0):
        a = 1 - a if flip else a
        return (a, b, z) if ns else (b, a, z)

    def V(a, b, z=0.0):
        a = -a if flip else a
        return (a, b, z) if ns else (b, a, z)
    return P, V


def hang(p_a, p_b, s0, s1, h, mat, normal, drop=0.0):
    """A garment pegged on the line from p_a to p_b, between s0 and s1 of the way along, hanging h
    (its top `drop` under the line), its face towards `normal`."""
    a, b = np.array(p_a, float), np.array(p_b, float)
    q0, q1 = a + (b - a) * s0, a + (b - a) * s1
    nrm = np.array(normal, float)
    nrm[2] = 0
    off = nrm / np.linalg.norm(nrm) * 0.012
    p0 = q0 + off - (0, 0, h + drop)
    so.quad(tuple(p0), tuple(q1 - q0), (0, 0, h), mat, tuple(nrm))
    peg = so.material("cl_peg", (196, 196, 190), grime=0.0)
    for s in (0.12, 0.88):                                  # two pegs
        q = q0 + (q1 - q0) * s + off * 1.3
        so.box(q[0], q[1], q[2] - drop - 0.05, 0.016, 0.016, 0.07, peg)


# --- the rotary airer ----------------------------------------------------------------------------
ARM = 0.485                         # the arms' tips: this far from the pole along x and along y
ARM_Z0 = 1.70                       # the arms' roots; they rise 10 degrees to their tips
ARM_Z1 = ARM_Z0 + ARM * math.sqrt(2) * math.tan(math.radians(10))
RINGS = (0.34, 0.50, 0.66, 0.82, 0.97)
ARMS = ((1, 1), (-1, 1), (-1, -1), (1, -1))    # to the square's corners: SE, SW, NW, NE


def _arm_point(k, f):
    dx, dy = ARMS[k % 4]
    t = 0.03 + f * (ARM - 0.03)
    return (0.5 + dx * t, 0.5 + dy * t, ARM_Z0 + (ARM_Z1 - ARM_Z0) * f)


def _ring_sag(f):
    return 0.012 + 0.025 * f


def rotary_airer(washing):
    """A rotary washing line, open: its pole in a ground socket, a hub, four arms out to the
    square's corners rising 10 degrees, a stay from a collar on the pole up to each arm, the lines
    in squares between them, sagging a little; with `washing` a few things pegged on."""
    galv = so.material("ra_galv", GALV, grime=0.06)
    alu = so.material("ra_alu", ALU, grime=0.04)
    line = so.material("ra_line", ROTARY_LINE, grime=0.0)
    _see_through(line, 0.55)                       # each face: a ray crosses two, 70% in all
    cap = so.material("ra_cap", (70, 74, 76), grime=0.0)
    c = 0.5
    so.cylinder(c, c, 0.0, 0.045, 0.03, so.material("ra_socket", (82, 84, 84)), sides=10)
    so.cylinder(c, c, 0.0, 0.022, 1.78, galv, sides=8)                    # the pole
    so.cylinder(c, c, 1.22, 0.038, 0.08, cap, sides=10)                   # the stays' collar
    so.cylinder(c, c, 1.64, 0.042, 0.10, cap, sides=10)                   # the hub
    so.cylinder(c, c, 1.74, 0.026, 0.07, cap, sides=8, r2=0.012)          # its top
    for k, (dx, dy) in enumerate(ARMS):
        tube((c + dx * 0.03, c + dy * 0.03, ARM_Z0), _arm_point(k, 1.0), 0.013, alu, sides=6)
        tube((c + dx * 0.025, c + dy * 0.025, 1.27), _arm_point(k, 0.5), 0.011, alu, sides=6)   # the stay
        tip = _arm_point(k, 1.0)
        so.box(tip[0], tip[1], tip[2] - 0.02, 0.035, 0.035, 0.04, cap)    # the arm's end cap
    for f in RINGS:
        for k in range(4):
            sagging(_arm_point(k, f), _arm_point(k + 1, f), _ring_sag(f), 0.014, line)
    if washing:
        sheet = cutout("sheet", SHEET_ROWS, CLOTH_PAL)
        shirt = cutout("shirt", SHIRT_ROWS, CLOTH_PAL)
        towel = cutout("towel", TOWEL_ROWS, CLOTH_PAL)
        pillow = cutout("pillow", PILLOW_ROWS, CLOTH_PAL)
        # Edges: k to k + 1 - SE->SW (the south side, in front), SW->NW (west), NW->NE (north, the
        # back), NE->SE (east). Each garment's top a little under the line's chord (its sag).
        hang(_arm_point(2, 0.97), _arm_point(3, 0.97), 0.08, 0.92, 0.72, sheet, (0, -1, 0), _ring_sag(0.97) * 0.7)
        hang(_arm_point(3, 0.82), _arm_point(0, 0.82), 0.18, 0.80, 0.56, shirt, (1, 0, 0), _ring_sag(0.82) * 0.7)
        hang(_arm_point(0, 0.66), _arm_point(1, 0.66), 0.10, 0.46, 0.32, towel, (0, 1, 0), _ring_sag(0.66) * 0.6)
        hang(_arm_point(0, 0.66), _arm_point(1, 0.66), 0.56, 0.92, 0.26, pillow, (0, 1, 0), _ring_sag(0.66) * 0.6)
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, 0.04, 1.8)]}


# --- the prop washing line, in pieces ------------------------------------------------------------
Z_HOOK, Z_EDGE, PROP_TOP = 1.86, 1.92, 2.06     # the line at a post, at every square's edge, on a prop


def line_z(kinds, b):
    """The line's height b along a whole of post, `kinds` (each "prop" or "line"), post: up from a
    post's hook to each square's edge, up to a prop's top at its square's middle, sagging between;
    every square edge at Z_EDGE, so the middles go in any order."""
    i = min(int(b), len(kinds) + 1)
    t = b - i
    kind = "post" if i in (0, len(kinds) + 1) else kinds[i - 1]
    if kind == "post":
        u = abs(t - 0.5) / 0.5                                 # 0 at the post, 1 at the edge
        return Z_HOOK + (Z_EDGE - Z_HOOK) * u
    if kind == "prop":
        u = 1 - abs(t - 0.5) / 0.5                             # 0 at the edges, 1 at the prop
        return Z_EDGE + (PROP_TOP - Z_EDGE) * u - 0.03 * 4 * u * (1 - u)
    return Z_EDGE - 0.06 * 4 * t * (1 - t)


def washing_line(run, kinds, washing):
    """A single line between two posts at the middles of the end squares, `kinds` the squares
    between ("prop": a wooden clothes prop at its middle leaning out to the front; "line": line
    alone); with `washing`, a shirt and a tea towel either side of each prop, a sheet on each
    line square. Built whole and cut into its squares' pieces."""
    P, V = runner(run, "E" if run == "NS" else "S")
    wood = so.material("wl_post", POST_WOOD, grime=0.12)
    line = so.material("wl_line", LINE, grime=0.0)
    prop = so.material("wl_prop", PROP_WOOD, grime=0.10)
    a, n = 0.5, len(kinds) + 2
    for b in (0.5, n - 0.5):
        x, y, _ = P(a, b)
        so.box(x, y, 0.0, 0.075, 0.075, 1.96, wood)
        so.box(x, y, 1.96, 0.085, 0.085, 0.03, wood)                      # its cap
        so.box(x, y, Z_HOOK - 0.03, 0.10 if run == "EW" else 0.02, 0.02 if run == "EW" else 0.10,
               0.03, so.material("wl_hook", (90, 92, 92)))                # the line's cleat
    bs = np.arange(0.5, n - 0.5 + 1e-6, 0.125)
    for b0, b1 in zip(bs, bs[1:]):
        beam(P(a, b0, line_z(kinds, b0)), P(a, b1, line_z(kinds, b1)), 0.014, line)
    nrm = V(1, 0, 0)
    if washing:
        sheet = cutout("sheet", SHEET_ROWS, CLOTH_PAL)
        shirt = cutout("shirt", SHIRT_ROWS, CLOTH_PAL)
        towel = cutout("towel", TOWEL_ROWS, CLOTH_PAL)
    for i, kind in enumerate(kinds, start=1):
        if kind == "prop":                                    # its foot out to the front, its notched top
            tube(P(a + 0.42, i + 0.5, 0.0), P(a + 0.01, i + 0.5, PROP_TOP - 0.01), 0.022, prop, sides=6)
            for d in (-1, 1):
                beam(P(a + 0.01, i + 0.5 + d * 0.012, PROP_TOP - 0.04), P(a + 0.01, i + 0.5 + d * 0.03, PROP_TOP + 0.03),
                     0.02, prop)
        if not washing:
            continue
        items = ((0.08, 0.42, 0.56, shirt), (0.58, 0.86, 0.30, towel)) if kind == "prop" else ((0.08, 0.92, 0.80, sheet),)
        for t0, t1, h, mat in items:
            b0, b1 = i + t0, i + t1
            hang(P(a, b0, line_z(kinds, b0)), P(a, b1, line_z(kinds, b1)), 0.0, 1.0, h, mat, nrm)
    geom = []
    for b in (0.5, n - 0.5):
        x, y, _ = P(a, b)
        geom.append(("box", x - 0.045, y - 0.045, 0.0, x + 0.045, y + 0.045, 2.0))
    return {"geometry": geom}


# --- bins, butt, compost bin ---------------------------------------------------------------------
def compost_bin():
    """The "Dalek": a dark green plastic cone, one taper from 0.8 m across at the foot
    to 0.55 at the top, three shallow ribs, a raised lid rim (the light catches its edge and the
    ribs' tops), the lid and its handle; the hatch at its foot, the same plastic in a slight
    relief, with a small handle (built south, turned to the south-east)."""
    body = so.material("cb_body", DALEK, grime=0.10)
    rim = so.material("cb_rim", DALEK_RIM, grime=0.05)
    rib = so.material("cb_rib", (94, 114, 97), grime=0.05)
    outline = so.material("cb_outline", (64, 80, 67), grime=0.04)   # the hatch's relief
    c, r0, r1, h = 0.5, 0.40, 0.275, 0.88

    def r(z):
        return r0 + (r1 - r0) * z / h
    so.cylinder(c, c, 0.0, r0, h, body, sides=16, r2=r1)
    for z in (0.24, 0.46, 0.68):                                             # shallow moulded ribs
        so.cylinder(c, c, z, r(z) + 0.006, 0.022, rib, sides=16, r2=r(z + 0.022) + 0.006)
    so.cylinder(c, c, h - 0.01, r1 + 0.028, 0.045, rim, sides=16)            # the raised lid rim
    so.cylinder(c, c, h + 0.035, r1 + 0.005, 0.055, body, sides=16, r2=0.13)   # the lid, conical
    so.box(c, c, h + 0.09, 0.15, 0.035, 0.03, rim)                           # its handle
    so.box(c - 0.065, c, h + 0.07, 0.025, 0.03, 0.025, rim)
    so.box(c + 0.065, c, h + 0.07, 0.025, 0.03, 0.025, rim)
    # The hatch: a slight relief round it, the panel in the same plastic, its handle.
    z0, z1 = 0.05, 0.29
    so.slab((c - 0.15, c + r(z0 - 0.02) - 0.006, z0 - 0.02), (0.30, 0, 0), (0, r(z1 + 0.02) - r(z0 - 0.02), z1 - z0 + 0.04),
            (0, 0.012, 0), outline)
    so.slab((c - 0.13, c + r(z0) + 0.002, z0), (0.26, 0, 0), (0, r(z1) - r(z0), z1 - z0), (0, 0.012, 0), body)
    so.box(c, c + r(z1 - 0.06) + 0.022, z1 - 0.07, 0.09, 0.02, 0.03, rim)
    spin(45)
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, 0.40, 0.98)]}


def water_butt():
    """A green 200 litre water butt (Harcostar-like: tapering out a little, two shallow ribs, a
    black lid) on its own black stand of four legs; the tap just above the stand, at
    watering-can height (built south, turned to the south-east)."""
    green = so.material("wb_green", BUTT_GREEN, grime=0.10)
    rib = so.material("wb_rib", tuple(int(v * 0.94) for v in BUTT_GREEN), grime=0.05)
    stand = so.material("wb_stand", (38, 40, 38), grime=0.06)
    lid = so.material("wb_lid", (34, 40, 34), grime=0.06)
    tap = so.material("wb_tap", (30, 32, 30), grime=0.0)
    c, z0, h, rb, rt = 0.5, 0.35, 0.85, 0.265, 0.29
    for dx, dy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):                      # the stand: four legs,
        so.box(c + dx * 0.16, c + dy * 0.16, 0.0, 0.05, 0.05, z0 - 0.04, stand)
    so.cylinder(c, c, 0.08, 0.20, 0.03, stand, sides=14)                      # a ring between them,
    so.cylinder(c, c, z0 - 0.04, 0.26, 0.04, stand, sides=16)                 # its top ring
    so.cylinder(c, c, z0, rb, h, green, sides=16, r2=rt)
    for z in (0.66, 0.96):                                                    # shallow ribs
        rr = rb + (rt - rb) * (z - z0) / h
        so.cylinder(c, c, z, rr + 0.004, 0.025, rib, sides=16)
    so.cylinder(c, c, z0 + h, rt + 0.01, 0.025, lid, sides=16)               # the lid: a black disc
    so.cylinder(c, c, z0 + h + 0.025, rt - 0.02, 0.02, lid, sides=16, r2=rt - 0.08)
    y = c + rb - 0.005
    so.box(c, y + 0.03, 0.40, 0.05, 0.07, 0.05, tap)                          # the tap's body
    so.box(c, y + 0.055, 0.35, 0.025, 0.025, 0.05, tap)                       # its spout, down
    so.box(c, y + 0.03, 0.45, 0.08, 0.016, 0.016, tap)                        # its lever
    spin(45)
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, 0.30, 1.24)]}


def dustbin():
    """A galvanised steel dustbin, dulled and streaked: three rolled hoops, a foot ring, a domed
    lid with its handle, handles on two sides."""
    galv = so.material("db_galv", pattern=streaked(GALV, (114, 118, 112)), grime=0.10)
    dark = so.material("db_dark", GALV_DARK, grime=0.08)
    c, h = 0.5, 0.66
    so.cylinder(c, c, 0.0, 0.225, 0.035, dark, sides=16)                   # the foot ring
    so.cylinder(c, c, 0.03, 0.235, h - 0.03, galv, sides=16, r2=0.252)
    for z in (0.12, 0.32, 0.52):                                            # rolled hoops
        rz = 0.235 + 0.017 * z / h
        so.cylinder(c, c, z, rz + 0.009, 0.03, dark, sides=16)
    so.cylinder(c, c, h, 0.268, 0.03, galv, sides=16)                      # the lid's rim
    so.sphere(c, c, h + 0.03, 0.262, galv, segments=16, rings=8, squash_z=0.30)   # the dome, to z 0.77
    so.box(c, c, h + 0.115, 0.18, 0.03, 0.025, dark)                        # its handle,
    so.box(c - 0.08, c, h + 0.09, 0.02, 0.03, 0.03, dark)                   # its lugs
    so.box(c + 0.08, c, h + 0.09, 0.02, 0.03, 0.03, dark)
    for d in (-1, 1):                                                       # side handles, E and W
        so.box(c + d * 0.27, c, 0.52, 0.025, 0.12, 0.025, dark)
        so.box(c + d * 0.258, c - 0.05, 0.50, 0.03, 0.02, 0.05, dark)
        so.box(c + d * 0.258, c + 0.05, 0.50, 0.03, 0.02, 0.05, dark)
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, 0.27, 0.80)]}


def _taper(c, z0, z1, bot, top, mat):
    """A box tapering up: bot and top (x0, x1, y0, y1) rectangles at z0 and z1."""
    pts = [(x, y, z0) for x, y in ((bot[0], bot[2]), (bot[1], bot[2]), (bot[1], bot[3]), (bot[0], bot[3]))]
    pts += [(x, y, z1) for x, y in ((top[0], top[2]), (top[1], top[2]), (top[1], top[3]), (top[0], top[3]))]
    centre = (c, c, (z0 + z1) / 2)
    quads = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    faces = [so._outward(pts, f, centre) for f in quads]
    return so._mesh(pts, faces, [[(0, 0), (1, 0), (1, 1), (0, 1)] for _ in faces], mat, "taper")


def wheelie_bin(colour):
    """A 240 litre two-wheeled wheelie bin, its front south (turned to its facing): the body
    tapering down, a rim, the lid with its front lip and the hinge at the back, the handle bar
    standing above the lid's back edge, the wheels at the bottom back corners, a moulded front
    panel with a white painted house number."""
    body_c, lid_c = (BIN_BODY, BIN_LID) if colour == "grey" else (BIN_GREEN, tuple(int(v * 1.08) for v in BIN_GREEN))
    body = so.material(f"wh_body_{colour}", body_c, grime=0.08)
    lid = so.material(f"wh_lid_{colour}", lid_c, grime=0.06)
    lip = so.material(f"wh_lip_{colour}", tuple(int(v * 0.88) for v in lid_c), grime=0.04)
    rim = so.material(f"wh_rim_{colour}", tuple(int(v * 0.80) for v in body_c), grime=0.04)
    rubber = so.material("wh_rubber", RUBBER, grime=0.0)
    hub = so.material("wh_hub", (96, 98, 100), grime=0.0)
    c, top = 0.5, 0.93
    _taper(c, 0.04, top, (c - 0.235, c + 0.235, c - 0.29, c + 0.20), (c - 0.29, c + 0.29, c - 0.33, c + 0.34), body)
    so.slab((c - 0.30, c - 0.35, top), (0.60, 0, 0), (0, 0.71, 0), (0, 0, 0.04), rim)      # the rim
    so.slab((c - 0.31, c - 0.36, top + 0.04), (0.62, 0, 0), (0, 0.75, 0), (0, 0, 0.035), lid)   # the lid
    so.slab((c - 0.31, c + 0.39, top - 0.02), (0.62, 0, 0), (0, 0.025, 0), (0, 0, 0.095), lip)  # its front lip
    tube((c - 0.28, c - 0.365, top + 0.05), (c + 0.28, c - 0.365, top + 0.05), 0.022, rim, sides=8)   # the hinge
    for d in (-1, 1):                                                       # the handle bar on its posts
        so.box(c + d * 0.23, c - 0.40, top - 0.10, 0.035, 0.04, 0.22, rim)
    tube((c - 0.25, c - 0.40, top + 0.12), (c + 0.25, c - 0.40, top + 0.12), 0.022, rim, sides=8)
    def front(z):                                                           # the sloping front's y at z
        return c + 0.20 + 0.14 * (z - 0.04) / (top - 0.04)
    so.quad((c - 0.17, front(0.30) + 0.004, 0.30), (0.34, 0, 0), (0, front(0.74) - front(0.30), 0.44),
            so.material(f"wh_panel_{colour}", tuple(int(v * 0.9) for v in body_c), grime=0.04), (0, 1, 0))
    num = cutout(f"number_{colour}", NUMBER_ROWS, {"w": (226, 226, 220)}, grime=0.06)
    so.quad((c - 0.08, front(0.60) + 0.009, 0.60), (0.16, 0, 0), (0, front(0.70) - front(0.60), 0.10), num, (0, 1, 0))
    so.box(c, c - 0.27, 0.06, 0.38, 0.08, 0.10, rim)                        # the axle housing
    for d in (-1, 1):                                                       # the wheels, at the back corners
        tube((c + d * 0.17, c - 0.31, 0.10), (c + d * 0.255, c - 0.31, 0.10), 0.10, rubber, sides=12)
        tube((c + d * 0.255, c - 0.31, 0.10), (c + d * 0.262, c - 0.31, 0.10), 0.045, hub, sides=10)
    so.box(c, c + 0.17, 0.0, 0.30, 0.06, 0.05, rim)                         # the front foot
    return {"geometry": [("box", 0.19, 0.08, 0.0, 0.81, 0.91, 1.10)]}


# --- dwarf conifers ------------------------------------------------------------------------------
CONIFERS = {
    # profile [(z, r)], colours dark, mid, light; the core's dark
    "blue": ([(0.0, 0.10), (0.06, 0.22), (0.22, 0.27), (0.45, 0.26), (0.70, 0.21), (0.90, 0.15),
              (1.06, 0.08), (1.20, 0.0)],
             (80, 106, 114), (108, 136, 144), (122, 146, 152), (74, 100, 108)),     # Ellwood's cypress
    "golden": ([(0.0, 0.11), (0.07, 0.24), (0.20, 0.31), (0.38, 0.33), (0.58, 0.30), (0.76, 0.22),
                (0.90, 0.11), (1.00, 0.0)],
               (125, 130, 56), (162, 160, 76), (186, 179, 91), (104, 114, 50)),    # Thuja 'Aurea Nana'
}


def spray_image(name, colours, seed, px=40):
    """A card's picture: vertical fans of scale-leaf foliage (narrow upright strokes) in a
    conifer's colours, a few light tips towards the top."""
    rng = np.random.default_rng(seed)
    img = np.zeros((px, px, 4), np.float32)
    yy, xx = np.mgrid[0:px, 0:px] + 0.5
    for _ in range(44):
        cx, cy = rng.uniform(0.15, 0.85, 2) * px
        if math.hypot(cx - px / 2, cy - px / 2) > px * 0.40:
            continue
        rx, ry = rng.uniform(1.3, 2.2), rng.uniform(4.5, 7.5)
        m = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
        weights = (0.25, 0.57, 0.18) if cy < px * 0.45 else (0.45, 0.50, 0.05)    # the light tips rarer, high up
        col = colours[int(rng.choice(3, p=weights))]
        j = rng.uniform(0.92, 1.06)
        img[m] = so.lin(tuple(min(255, int(v * j)) for v in col))
    _fill_clear(img)
    b = bpy.data.images.new(name, px, px, alpha=True, float_buffer=True)
    b.pixels = img[::-1].ravel()
    return b


def conifer(kind):
    """A dwarf conifer in the ground: a dense solid of revolution (unevenly round) in speckled
    foliage, a darker greener core, sprays of foliage cards over it for a broken edge, the lowest
    ones darker (the shade at its foot)."""
    profile, dark, mid, light, core_dark = CONIFERS[kind]
    rng = random.Random(41 if kind == "blue" else 42)
    core = so.material(f"cf_core_{kind}", pattern=speckle(core_dark, mid, 46.0), grime=0.10)
    lathe(0.5, 0.5, profile, core, sides=14, jitter=0.06, seed=rng.randrange(1000))
    shade = tuple(int(v * 0.82) for v in dark)
    sets = {}
    for tier, cols in (("lit", (dark, mid, light)), ("low", (shade, dark, mid))):
        sets[tier] = []
        for k in range(4):
            img = spray_image(f"cf_spray_{kind}_{tier}_{k}", cols, 100 * k + len(kind) + len(tier))
            sets[tier].append(_clamp_edges(so.material(f"cf_card_{kind}_{tier}_{k}", image=img, interp="Linear",
                                                       alpha=img, grime=0.0)))
    zs, rs = [p[0] for p in profile], [p[1] for p in profile]
    height = zs[-1]
    size = 0.20
    for _ in range(90):
        z = height * rng.uniform(0.04, 0.97)
        r = float(np.interp(z, zs, rs)) * rng.uniform(0.96, 1.07)
        t = rng.uniform(0, 2 * math.pi)
        slope = (float(np.interp(z + 0.02, zs, rs)) - float(np.interp(z - 0.02, zs, rs))) / 0.04
        n = np.array((math.cos(t), math.sin(t), -0.5 * slope))        # tilted up only half the surface's
        n /= np.linalg.norm(n)
        p = np.array((0.5 + r * math.cos(t), 0.5 + r * math.sin(t), z))
        p[0], p[1] = np.clip(p[:2], 0.04 + size / 2, 0.96 - size / 2)
        u = np.cross(n, (0, 0, 1.0))
        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else np.array((1.0, 0, 0))
        v = np.cross(n, u)
        a = rng.uniform(-0.3, 0.3)                                          # roughly upright: fans
        u, v = u * math.cos(a) + v * math.sin(a), -u * math.sin(a) + v * math.cos(a)
        mats = sets["low" if z < 0.28 * height else "lit"]
        so.quad(tuple(p - (u + v) * size / 2), tuple(u * size), tuple(v * size), rng.choice(mats), tuple(n))
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, max(rs) * 0.85, height)]}


# --- the rabbit hutch ----------------------------------------------------------------------------
HA0, HA1 = 0.20, 0.80               # the hutch's back and front, across
HB0, HB1, HB_DIV = 0.25, 1.75, 1.25 # its ends and the divider (mesh run | sleeping), along
LEG, HZ_BACK, HZ_FRONT = 0.32, 0.88, 1.00


def hutch(run, front):
    """A two-compartment rabbit hutch on legs, 1.5 m long, 0.6 deep: its front (S, E, N or W) a
    wire-mesh door over the run (west/north) and a solid door over the sleeping end; boarded
    sides; a green mineral felt roof sloping down to the back, fascia and barge boards, battens
    down the slope at its ends and middle (as the shed's)."""
    P, V = runner(run, front)
    wood = so.material("hu_wood", pattern=courses(HUTCH_WOOD, HUTCH_TRIM, 0.11, 0.012), grime=0.10)
    trim = so.material("hu_trim", HUTCH_TRIM, grime=0.08)
    batten = so.material("hu_batten", tuple(int(v * 1.06) for v in HUTCH_WOOD), grime=0.08)
    roof = so.material("hu_felt", pattern=felt(FELT), grime=0.06)
    iron = so.material("hu_iron", (40, 40, 42), grime=0.0)
    prism(P, HA0, HA1, HB0, HB1, LEG, HZ_BACK, HZ_FRONT - 0.02, wood)       # the body
    for a in (HA0 + 0.03, HA1 - 0.03):                                      # legs
        for b in (HB0 + 0.03, HB1 - 0.03):
            x, y, _ = P(a, b)
            so.box(x, y, 0.0, 0.05, 0.05, LEG, trim)
    # The front: the mesh door (wire over the dark inside), its frame, the sleeping end's door.
    zf0, zf1 = LEG + 0.05, HZ_FRONT - 0.08
    mesh = so.material("hu_mesh", pattern=so.grid(HUTCH_WIRE, INSIDE, 16, 9, bar=0.20, border=0.0), grime=0.03)
    so.quad(P(HA1 + 0.002, HB0 + 0.04, zf0), V(0, HB_DIV - HB0 - 0.06, 0), V(0, 0, zf1 - zf0), mesh, V(1, 0, 0))
    for b0, b1 in ((HB0, HB_DIV), (HB_DIV, HB1)):                           # door frames
        so.slab(P(HA1, b0, zf0 - 0.04), V(0.02, 0, 0), V(0, b1 - b0, 0), V(0, 0, 0.045), batten)
        so.slab(P(HA1, b0, zf1), V(0.02, 0, 0), V(0, b1 - b0, 0), V(0, 0, 0.045), batten)
        so.slab(P(HA1, b0, zf0), V(0.02, 0, 0), V(0, 0.045, 0), V(0, 0, zf1 - zf0), batten)
    so.slab(P(HA1, HB1 - 0.045, zf0), V(0.02, 0, 0), V(0, 0.045, 0), V(0, 0, zf1 - zf0), batten)
    so.slab(P(HA1, HB_DIV - 0.025, zf0), V(0.022, 0, 0), V(0, 0.05, 0), V(0, 0, zf1 - zf0), batten)   # divider
    door = so.material("hu_door", pattern=so.grid(HUTCH_TRIM, HUTCH_WOOD, 4, 1, bar=0.10, border=0.0), grime=0.10)
    so.quad(P(HA1 + 0.003, HB_DIV + 0.025, zf0), V(0, HB1 - HB_DIV - 0.07, 0), V(0, 0, zf1 - zf0), door, V(1, 0, 0))
    for z in (zf0 + 0.08, zf1 - 0.10):                                      # hinges
        so.slab(P(HA1 + 0.02, HB1 - 0.15, z), V(0.008, 0, 0), V(0, 0.10, 0), V(0, 0, 0.02), iron)
        so.slab(P(HA1 + 0.02, HB0 + 0.06, z), V(0.008, 0, 0), V(0, 0.08, 0), V(0, 0, 0.02), iron)
    for b in (HB_DIV + 0.03, HB_DIV - 0.09):                                # turnbuckles
        so.slab(P(HA1 + 0.02, b, (zf0 + zf1) / 2), V(0.012, 0, 0), V(0, 0.06, 0), V(0, 0, 0.025), iron)
    # The roof: felt on a deck sloping to the back; fascias front and back, barge boards at the
    # ends, battens down the slope at both ends and the middle (where the pieces are cut).
    s = (HZ_FRONT - HZ_BACK) / (HA1 - HA0)
    a0, a1 = HA0 - 0.05, HA1 + 0.07
    rb0, rb1 = HB0 - 0.05, HB1 + 0.05
    zr0 = HZ_BACK - s * 0.05 - 0.02                                         # the deck's underside at a0
    rise = s * (a1 - a0)
    so.slab(P(a0, rb0, zr0), V(a1 - a0, 0, rise), V(0, rb1 - rb0, 0), V(0, 0, 0.035), roof)
    for a, z in ((a1, zr0 + rise), (a0 - 0.02, zr0)):                       # fascias, front and back
        so.slab(P(a, rb0, z - 0.05), V(0.02, 0, 0), V(0, rb1 - rb0, 0), V(0, 0, 0.08), trim)
    for b in (rb0 - 0.02, rb1):                                             # barge boards
        so.slab(P(a0 - 0.02, b, zr0 - 0.05), V(a1 - a0 + 0.04, 0, rise), V(0, 0.02, 0), V(0, 0, 0.08), trim)
    for b in (rb0 + 0.02, 1.0, rb1 - 0.02):                                 # battens down the slope
        so.slab(P(a0, b - 0.02, zr0 + 0.035), V(a1 - a0, 0, rise), V(0, 0.04, 0), V(0, 0, 0.022), trim)
    x0, y0, _ = P(HA0, HB0)
    x1, y1, _ = P(HA1 + 0.03, HB1)
    return {"geometry": [("box", min(x0, x1), min(y0, y1), 0.0, max(x0, x1), max(y0, y1), 1.02)]}


# --- the coal bunker -----------------------------------------------------------------------------
CA0, CA1 = 0.16, 0.86               # back, front (across)
CB0, CB1 = 0.35, 1.65               # its ends (along): 1.3 m
CZ_BACK, CZ_FRONT = 0.94, 0.72


def coal_bunker(run, front):
    """A precast concrete coal bunker: corner posts and slotted planks (grey, aggregate showing,
    green-black staining low down), a one-piece lid sloping to the front, the shovel-out hatch at
    the front's foot (a galvanised slide in runners) with coal dust round it and on the ground."""
    P, V = runner(run, front)
    planks = so.material("co_planks", pattern=concrete(CONCRETE, CONCRETE_JOINT), grime=0.0)
    post = so.material("co_post", pattern=concrete(tuple(int(v * 0.96) for v in CONCRETE)), grime=0.0)
    lid = so.material("co_lid", pattern=concrete(tuple(int(v * 0.90) for v in CONCRETE), stain_h=0.0),
                      grime=0.0)
    galv = so.material("co_galv", GALV, grime=0.10)
    coal = so.material("co_coal", COAL, grime=0.0)
    s = (CZ_FRONT - CZ_BACK) / (CA1 - CA0)
    prism(P, CA0 + 0.02, CA1 - 0.02, CB0 + 0.02, CB1 - 0.02, 0.0, CZ_BACK - 0.01, CZ_FRONT - 0.01, planks)
    for a in (CA0, CA1 - 0.09):                                             # corner posts, up to the lid
        for b in (CB0, CB1 - 0.09):
            prism(P, a, a + 0.09, b, b + 0.09, 0.0, CZ_BACK + s * (a - CA0), CZ_BACK + s * (a + 0.09 - CA0), post)
    a0, a1 = CA0 - 0.03, CA1 + 0.05                                         # the lid, a little overhang
    so.slab(P(a0, CB0 - 0.03, CZ_BACK + s * (a0 - CA0)), V(a1 - a0, 0, s * (a1 - a0)), V(0, CB1 - CB0 + 0.06, 0),
            V(0, 0, 0.05), lid)
    # The hatch: the dark opening, coal in it, the slide raised a little in its runners; dust.
    so.quad(P(CA1 - 0.015, 0.84, 0.03), V(0, 0.32, 0), V(0, 0, 0.18), coal, V(1, 0, 0))
    so.slab(P(CA1 - 0.012, 0.82, 0.15), V(0.02, 0, 0), V(0, 0.36, 0), V(0, 0, 0.17), galv)
    for b in (0.80, 1.18):
        so.slab(P(CA1 - 0.012, b, 0.03), V(0.03, 0, 0), V(0, 0.02, 0), V(0, 0, 0.30), galv)
    so.slab(P(CA1 + 0.008, 0.96, 0.26), V(0.015, 0, 0), V(0, 0.08, 0), V(0, 0, 0.025), so.material("co_grip", GALV_DARK))
    wall = smudge("co_dust_wall", (28, 28, 30), 24, 12, 0.95, 3)            # dust on the front round the hatch
    so.quad(P(CA1 - 0.016, 0.70, 0.0), V(0, 0.60, 0), V(0, 0, 0.40), wall, V(1, 0, 0))
    ground = smudge("co_dust_ground", (26, 26, 28), 24, 16, 0.85, 4)        # and on the ground in front
    so.quad(P(CA1 + 0.0, 0.72, 0.003), V(0, 0.56, 0), V(0.13, 0, 0), ground, (0, 0, 1))
    x0, y0, _ = P(CA0, CB0)
    x1, y1, _ = P(CA1, CB1)
    return {"geometry": [("box", min(x0, x1), min(y0, y1), 0.0, max(x0, x1), max(y0, y1), 1.0)]}


# --- the rabbit run ------------------------------------------------------------------------------
RA0, RA1, RB0, RB1, RH = 0.05, 0.95, 0.10, 1.90, 0.65     # 0.9 wide, 1.8 long, 0.65 to the ridge
COVER = 1.45                        # the boarded shelter from here to the far end


def rabbit_run(run):
    """A triangular rabbit run, 2 x 1 squares: a timber base, A-frame ends, a ridge along the run,
    rafters at its middle (on the pieces' cut), grey welded mesh on the slopes and the near (west
    or north) end, see-through; the far end and the slopes' last quarter boarded (the shelter)."""
    P, V = runner(run, "E" if run == "NS" else "S")
    wood = so.material("rr_wood", RUN_WOOD, grime=0.12)
    plank = tuple(int(v * 0.72) for v in RUN_WOOD)
    boards = so.material("rr_boards", pattern=so.grid(plank, RUN_WOOD, 5, 1, bar=0.08, border=0.0), grime=0.12)
    t, am = 0.045, (RA0 + RA1) / 2
    for a in (RA0 + t / 2, RA1 - t / 2):                                    # the base
        beam(P(a, RB0, t / 2), P(a, RB1, t / 2), t, wood)
    for b in (RB0 + t / 2, RB1 - t / 2):
        beam(P(RA0, b, t / 2), P(RA1, b, t / 2), t, wood)
    for b in (RB0 + t / 2, 1.0, RB1 - t / 2):                               # A-frames and rafters
        beam(P(RA0 + 0.02, b, 0.02), P(am, b, RH), t, wood)
        beam(P(RA1 - 0.02, b, 0.02), P(am, b, RH), t, wood)
    beam(P(am, RB0, RH), P(am, RB1, RH), t, wood)                           # the ridge
    slope = math.hypot(am - RA0, RH)
    for a0, d in ((RA0, -1), (RA1, 1)):
        nrm = V(d * RH, 0, am - RA0)
        m = wire_mesh(f"rr_mesh_{d}", WIRE, (COVER - RB0) / 0.07, slope / 0.07)
        so.quad(P(a0, RB0, t), V(0, COVER - RB0, 0), V(am - a0, 0, RH - t), m, nrm)
        so.quad(P(a0, COVER, t), V(0, RB1 - COVER, 0), V(am - a0, 0, RH - t), boards, nrm)   # the shelter's roof
    end = wire_mesh("rr_mesh_end", WIRE, (RA1 - RA0) / 0.07, RH / 0.07)
    pts = [P(RA0, RB0 + 0.01, t), P(RA1, RB0 + 0.01, t), P(am, RB0 + 0.01, RH)]
    so._mesh(pts, [so._outward(pts, [0, 1, 2], P(am, RB0 + 1, 0.2))], [[(0, 0), (1, 0), (0.5, 1)]], end, "end")
    pts = [P(RA0, RB1 - 0.01, t), P(RA1, RB1 - 0.01, t), P(am, RB1 - 0.01, RH)]
    so._mesh(pts, [so._outward(pts, [0, 1, 2], P(am, RB1 - 1, 0.2))], [[(0, 0), (1, 0), (0.5, 1)]],
             so.material("rr_end", pattern=so.grid(plank, RUN_WOOD, 1, 4, bar=0.08, border=0.0), grime=0.12), "end")
    x0, y0, _ = P(RA0, RB0)
    x1, y1, _ = P(RA1, RB1)
    return {"geometry": [("box", min(x0, x1), min(y0, y1), 0.0, max(x0, x1), max(y0, y1), RH)]}


# --- the sheet -----------------------------------------------------------------------------------
slot = so.slot
WHOLE = {}                          # a piece's slot name -> its whole's size in squares (nx, ny)


def pieces(name, builder, args, which, run, length=2):
    """Slots for some of a multi-square whole's pieces: `which` [(its square's index along the
    run, the slot name's suffix)]; the whole `length` squares long along `run`."""
    out = []
    for k, suffix in which:
        WHOLE[name + suffix] = (length, 1) if run == "EW" else (1, length)
        out.append(slot(name + suffix, builder, args, None, (k, 0) if run == "EW" else (0, k)))
    return out


g = [slot("rotary_airer", rotary_airer, (False,)), slot("rotary_airer_washing", rotary_airer, (True,)),
     slot("compost_bin", compost_bin), slot("water_butt", water_butt), slot("dustbin", dustbin),
     slot("conifer_blue", conifer, ("blue",)), slot("conifer_golden", conifer, ("golden",)), slot("empty")]
g += [slot(f"wheelie_bin_{c}_{f}", wheelie_bin, (c,), f) for c in ("grey", "green") for f in so.FACINGS]
for run, (start, end) in (("EW", ("W", "E")), ("NS", ("N", "S"))):
    L = f"washing_line_{run}_"
    g += pieces(L, washing_line, (run, ("prop",), False), [(0, f"post_{start}")], run, 3)
    g += pieces(L, washing_line, (run, ("prop",), True), [(1, "prop_washing")], run, 3)
    g += pieces(L, washing_line, (run, ("prop",), False), [(2, f"post_{end}"), (1, "prop")], run, 3)
    g += pieces(L, washing_line, (run, ("line",), False), [(1, "line")], run, 3)
    g += pieces(L, washing_line, (run, ("line",), True), [(1, "line_washing")], run, 3)
    g += pieces(f"rabbit_run_{run}_", rabbit_run, (run,), [(k, f"{k}0" if run == "EW" else f"0{k}") for k in (0, 1)],
                run)
for f, run in (("S", "EW"), ("E", "NS"), ("N", "EW"), ("W", "NS")):
    g += pieces(f"hutch_{f}_", hutch, (run, f), [(k, f"{k}0" if run == "EW" else f"0{k}") for k in (0, 1)], run)
for f, run in (("S", "EW"), ("E", "NS"), ("N", "EW"), ("W", "NS")):
    g += pieces(f"coal_bunker_{f}_", coal_bunker, (run, f), [(k, f"{k}0" if run == "EW" else f"0{k}") for k in (0, 1)],
                run)
so.SHEETS[SHEET] = g + [slot("empty")] * (-len(g) % 8)


def harden_cuts(only):
    """The pieces' pixels on a cut between two of a thing's squares made whole. The render's filter
    left them 75-90% alpha (the edge of the square falls through the pixel), so two pieces side by
    side showed a faint line of what is behind; and a ray through the cut that missed the cut-off
    roof hit the body under it, tinting the roof's edge (orange dashes on the hutch's). A pixel is
    on a cut when its map position (the .npy) is within 0.03 m of an edge of the square that
    another piece adjoins. Where the same surface goes on 4 and 8 px inwards (its depth in line),
    the pixel takes that surface's colour and alpha (see-through mesh stays as see-through);
    where it does not (a rafter lying on the cut), it keeps its colour, made opaque if it was
    mostly so."""
    out_dir = os.path.join(so.RENDERS, SHEET)
    for k, (name, _b, _a, _f, grid) in enumerate(so.SHEETS[SHEET]):
        if grid is None or (only and name not in only):
            continue
        nx, ny = WHOLE[name]
        png, npy = (os.path.join(out_dir, f"{k:02d}_{name}{ext}") for ext in (".png", ".npy"))
        pos = np.load(npy)
        img = bpy.data.images.load(png)
        w, h = img.size
        px = np.array(img.pixels[:], np.float32).reshape(h, w, 4)[::-1]
        src = px.copy()
        done = 0
        # (axis, edge, the screen step inwards: map +x is (+2, +1) px, map +y (-2, +1))
        for axis, n, gpos in ((0, nx, grid[0]), (1, ny, grid[1])):
            for edge, ok in ((0.0, gpos > 0), (1.0, gpos < n - 1)):
                if not ok:
                    continue
                sx = (2 if axis == 0 else -2) * (1 if edge == 0 else -1)
                sy = 1 if edge == 0 else -1
                near = (np.abs(pos[..., axis] - edge) < 0.03) & (pos[..., 3] > 0.5) & (src[..., 3] > 0)
                for y, x in zip(*np.nonzero(near)):
                    done += 1
                    q = [(y + k2 * sy, x + k2 * sx) for k2 in (2, 4)]
                    if all(0 <= a < h and 0 <= b < w and pos[a, b, 3] > 0.5 for a, b in q):
                        d0, d1, d2 = (pos[a, b, 0] + pos[a, b, 1] + 0.675 * pos[a, b, 2] for a, b in [(y, x)] + q)
                        if abs(d0 - 2 * d1 + d2) < 0.012:             # one plane: the same surface
                            px[y, x] = src[q[0]]
                            continue
                    if src[y, x, 3] >= 0.55:
                        px[y, x, 3] = 1.0
        img.pixels = px[::-1].ravel()
        img.filepath_raw = png
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)
        print(f"{SHEET} slot {k:2d} {name}: {done} cut pixels mended")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    so.render_sheet(SHEET, set(args))
    harden_cuts(set(args))
