"""A UK supermarket car park's furniture (1990s-2000s), rendered at the game's camera
(street_objects.py's), as its sheets are.

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b -P car_park_objects.py -- [slot ...]
    python street_sheet.py car_park_uk_01        (the sheet and its depth picture)
    python car_park_objects.py --preview         (the Knoxmap venv's Python: pictures on car-park tarmac,
                                                  asset_creator/build/preview/car_park/)

car_park_uk_01:
- a trolley shelter: a dark green painted steel frame, a barrel-vaulted opal
  polycarbonate roof (a little see-through; capping bars over its sheet joins, which
  fall on the pieces' cuts), a red fascia band along both eaves and
  round both arched ends, side guide rails, a trolley sign hung in each end, and seven
  nested trolleys (galvanised wire baskets, red handles) - open at both ends. It
  stands in one car-park bay (3 squares wide, 5 deep), centred, along the bay's depth:
  1 square wide and 3 long. Built whole, then each square's piece cut out
  (street_objects.piece(), as the benches and the bus shelter are): running along
  the map's y axis (NS: north end, middle, south end) and along x (EW: west end,
  middle, east end). The trolleys' handles face south (NS) or east (EW), towards
  the viewer.
- bottle banks: the classic glass "igloo" (a tapered drum, a domed top, a lifting
  knob, two rubber-flapped apertures high on the dome and a white notice under the
  front one), green, brown and clear (white); round, so one sprite each (its front
  faces south-east, towards the camera).
- a clothes bank: a tall blue steel box, a drum chute in its front, white notices
  front and sides; its front S, E, N, W.

Sizes as the real ones, cut to fit a square where they are bigger (an igloo is
1.6 m across in life: here 0.96 m, 1.16 m to its knob, the bell shape kept; the
shelter 0.98 m wide, 2.3 m to its ridge).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHEET = "car_park_uk_01"


# --- preview (ordinary Python: numpy, PIL) -------------------------------------------------------
def preview() -> int:
    """Each sprite on a car-park tarmac square (RGB 100, 100, 100), and the shelters'
    pieces put together in place, at 1x and 3x: build/preview/car_park/."""
    import json
    from PIL import Image

    rdir = os.path.join(ROOT, "renders", SHEET)
    out = os.path.join(ROOT, "build", "preview", "car_park")
    os.makedirs(out, exist_ok=True)
    slots = json.load(open(os.path.join(rdir, "manifest.json")))["slots"]
    tiles = {}
    for e in slots:
        p = os.path.join(rdir, f"{e['slot']:02d}_{e['name']}.png")
        if os.path.exists(p):
            tiles[e["name"]] = Image.open(p).convert("RGBA")
    ys, xs = np.mgrid[0:256, 0:128] + 0.5
    wx = ((xs - 64) / 64 + (ys - 192) / 32) / 2
    wy = ((ys - 192) / 32 - (xs - 64) / 64) / 2
    dia = (wx >= 0) & (wx < 1) & (wy >= 0) & (wy < 1)
    floor = np.zeros((256, 128, 4), np.uint8)
    floor[dia] = (100, 100, 100, 255)
    edge = dia & ((wx < 0.02) | (wx > 0.98) | (wy < 0.02) | (wy > 0.98))
    floor[edge] = (92, 92, 92, 255)                          # the square's edge, faintly
    floor = Image.fromarray(floor, "RGBA")

    def scene(things, n_x, n_y, name, bay=None):
        """things {(x, y): sprite name} over a tarmac floor n_x x n_y squares, drawn back to front;
        `bay` (x0, y0, x1, y1) marks a bay's white lines."""
        ox = (n_y - 1) * 64
        w, h = (n_x + n_y) * 64, (n_x + n_y) * 32 + 192
        img = Image.new("RGBA", (w, h), (40, 40, 40, 255))
        cells = sorted(((x, y) for x in range(n_x) for y in range(n_y)), key=lambda p: (p[0] + p[1], p[0]))
        for x, y in cells:
            img.alpha_composite(floor, ((x - y) * 64 + ox, (x + y) * 32))
        if bay is not None:                                   # bay lines: white paint on the floor
            from PIL import ImageDraw
            d = ImageDraw.Draw(img)
            x0, y0, x1, y1 = bay

            def px(mx, my):
                return ((mx - my) * 64 + ox + 64, (mx + my) * 32 + 192)
            for a, b in (((x0, y0), (x0, y1)), ((x1, y0), (x1, y1)), ((x0, y0), (x1, y0))):
                d.line([px(*a), px(*b)], fill=(220, 220, 214, 255), width=2)
        for x, y in cells:
            if (x, y) in things and things[(x, y)] in tiles:
                img.alpha_composite(tiles[things[(x, y)]], ((x - y) * 64 + ox, (x + y) * 32))
        img.save(os.path.join(out, name + ".png"))
        img.resize((img.width * 3, img.height * 3), Image.NEAREST).save(os.path.join(out, name + "_x3.png"))
        return img

    # Every sprite alone on its square, 8 to a row.
    names = [e["name"] for e in slots if e["name"] in tiles]
    rows = -(-len(names) // 8)
    sheet = Image.new("RGBA", (8 * 128, rows * 256), (40, 40, 40, 255))
    for i, nm in enumerate(names):
        cell = Image.new("RGBA", (128, 256), (0, 0, 0, 0))
        cell.alpha_composite(floor)
        cell.alpha_composite(tiles[nm])
        sheet.alpha_composite(cell, ((i % 8) * 128, (i // 8) * 256))
    sheet.save(os.path.join(out, "sprites.png"))
    sheet.resize((sheet.width * 3, sheet.height * 3), Image.NEAREST).save(os.path.join(out, "sprites_x3.png"))
    # The shelters in a bay each (3 wide x 5 deep), the pieces in place.
    scene({(1, 1): "trolley_shelter_NS_00", (1, 2): "trolley_shelter_NS_01", (1, 3): "trolley_shelter_NS_02"},
          3, 5, "shelter_NS", bay=(0, 0, 3, 5))
    scene({(1, 1): "trolley_shelter_EW_00", (2, 1): "trolley_shelter_EW_10", (3, 1): "trolley_shelter_EW_20"},
          5, 3, "shelter_EW", bay=(0, 0, 5, 3))
    # A recycling corner: the banks in a row, the clothes bank each way, a shelter behind.
    scene({(1, 1): "trolley_shelter_EW_00", (2, 1): "trolley_shelter_EW_10", (3, 1): "trolley_shelter_EW_20",
           (1, 3): "bottle_bank_green", (2, 3): "bottle_bank_brown", (3, 3): "bottle_bank_clear",
           (4, 3): "clothes_bank_S", (5, 2): "clothes_bank_W", (0, 3): "clothes_bank_E", (5, 4): "clothes_bank_N"},
          7, 6, "recycling_corner")
    print("wrote", out)
    return 0


if __name__ == "__main__" and "--preview" in sys.argv:
    sys.exit(preview())

import bpy  # noqa: E402

sys.path.insert(0, HERE)
import street_objects as so  # noqa: E402

FRAME_GREEN = (44, 76, 58)          # painted steel (RAL 6005-ish), the neutral store-less colour
ROOF_OPAL = (196, 206, 202)         # opal polycarbonate
FASCIA_RED = (192, 44, 40)          # the fascia band and the trolleys' handles
WIRE = (182, 186, 188)              # a trolley's galvanised wire
WIRE_DARK = (92, 96, 98)            # through the wire: the basket's shadowed inside
RUBBER = (26, 26, 28)
GALV = (158, 164, 166)
BANK_COLOURS = {"green": (44, 110, 62), "brown": (114, 72, 40), "clear": (216, 220, 218)}
BOTTLE_TINT = {"green": (44, 110, 62), "brown": (114, 72, 40), "clear": (120, 168, 176)}
CLOTHES_BLUE = (36, 72, 148)
NOTICE = (236, 236, 230)


def picture(name, rows, palette):
    """A small image from rows of characters (one a pixel, top row first), each a
    palette colour - a pictogram or a notice's suggestion of text, closest-sampled."""
    h, w = len(rows), len(rows[0])
    px = np.zeros((h, w, 4), np.float32)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            px[r, c] = so.lin(palette[ch])
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    img.pixels = px[::-1].ravel()
    return img


TROLLEY_SIGN = ["............",                         # a trolley, solid: bold enough to read at 1x
                "kk..........",
                ".k.kkkkkkkk.",
                "..kkkkkkkkk.",
                "..kkkkkkkk..",
                "...kkkkkkk..",
                "...k.....k..",
                "..kk....kk.."]
BANK_NOTICE = ["wwwwwwwwww",
               "wkkkkkkkkw",
               "wwwwwwwwww",
               "wkkkkkwkkw",
               "wwwwwwwwww",
               "wwwwccwwww",
               "wwwwccwwww",
               "wwwccccwww",
               "wwwccccwww",
               "wwwccccwww",
               "wwwccccwww",
               "wwwwwwwwww",
               "wkkkwkkkkw",
               "wwwwwwwwww"]
CLOTHES_FRONT = ["wwwwwwwwwwwwwwwwwwwwwwww",           # a T-shirt and lines of text, the panel's shape (2.4 : 1)
                 "wwwbbwwbbwwwwkkkkkkkkkww",
                 "wwbbbbbbbbwwwwwwwwwwwwww",
                 "wbbbbbbbbbbwwkkkkkkkwwww",
                 "wwwbbbbbbwwwwwwwwwwwwwww",
                 "wwwbbbbbbwwwwkkkkkkkkkww",
                 "wwwbbbbbbwwwwwwwwwwwwwww",
                 "wwwbbbbbbwwwwkkkkwkkkwww",
                 "wwwbbbbbbwwwwwwwwwwwwwww",
                 "wwwwwwwwwwwwwwwwwwwwwwww"]
CLOTHES_SIDE = ["wwwwwwwwww",
                "wwrrwwrrww",
                "wrrrrrrrrw",
                "wrrrrrrrrw",
                "wwrrrrrrww",
                "wwwrrrrwww",
                "wwwwrrwwww",
                "wwwwwwwwww",
                "wkkkkkkkkw",
                "wwwwwwwwww",
                "wkkkkkwkkw",
                "wwwwwwwwww"]


def disc(c, normal, r, mat, sides=12):
    """A flat round face of radius r centred at c (map metres), its front towards `normal`."""
    c, n = np.array(c, float), np.array(normal, float)
    n /= np.linalg.norm(n)
    u = np.cross(n, (0, 0, 1.0))
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array((1.0, 0, 0))
    v = np.cross(u, n)
    pts, uvs = [], []
    for k in range(sides):
        t = 2 * math.pi * k / sides
        pts.append(tuple(c + r * (math.cos(t) * u + math.sin(t) * v)))
        uvs.append((0.5 + 0.5 * math.cos(t), 0.5 + 0.5 * math.sin(t)))
    f = so._outward(pts, list(range(sides)), tuple(c - n))
    return so._mesh(pts, [f], [[uvs[i] for i in f]], mat, "disc")


def notice(c, normal, w, h, mat):
    """A flat w x h notice centred at c (map metres), facing `normal` (horizontal), upright."""
    nx, ny = normal[0], normal[1]
    rx, ry = ny, -nx                                         # the viewer's right, facing it
    p0 = (c[0] - rx * w / 2, c[1] - ry * w / 2, c[2] - h / 2)
    so.quad(p0, (rx * w, ry * w, 0), (0, 0, h), mat, (nx, ny, 0))


# --- the trolley shelter -------------------------------------------------------------------------
LENGTH = 3.0                        # squares along the bay's depth
EAVE, RIDGE = 2.05, 2.30            # the roof's eaves and ridge (m)
A0, A1 = 0.01, 0.99                 # the roof's edges across (the square: 0..1)
POSTS_B = (0.06, 1.50, 2.94)        # post lines along the shelter
POSTS_A = (0.06, 0.94)


def trolley_shelter(run):
    """The shelter whole: across (a, 0..1) and along (b, 0..3) the bay; `run` NS
    puts b along map y (southwards), EW along map x (eastwards). (a, b) -> map is a
    reflection in the x = y diagonal for EW, which keeps the sides the camera sees
    (b's far end and a's far side) the same: the two are mirror images."""
    ns = run == "NS"

    def P(a, b, z=0.0):
        return (a, b, z) if ns else (b, a, z)

    def V(a, b, z):                                          # a vector: as a point
        return P(a, b, z)

    def B(a, b, z0, sa, sb, sz, mat):
        x, y, _ = P(a, b)
        sx, sy, _ = P(sa, sb)
        so.box(x, y, z0, sx, sy, sz, mat)

    frame = so.material("tsh_frame", FRAME_GREEN, grime=0.10)
    fascia = so.material("tsh_fascia", FASCIA_RED, grime=0.06)
    roof = so.material("tsh_roof", ROOF_OPAL, grime=0.10)
    cap = so.material("tsh_cap", (150, 158, 156), grime=0.06)
    _see_through(roof, 0.30)
    wire = so.material("tsh_wire", WIRE, grime=0.05)
    rubber = so.material("tsh_rubber", RUBBER, grime=0.0)
    handle = so.material("tsh_handle", FASCIA_RED, grime=0.04)

    # The frame: posts, eave beams, side guide rails.
    for b in POSTS_B:
        for a in POSTS_A:
            B(a, b, 0.0, 0.06, 0.06, EAVE, frame)
            B(a, b, 0.0, 0.14, 0.14, 0.02, frame)                         # foot plate
    for a in POSTS_A:
        B(a, LENGTH / 2, EAVE - 0.10, 0.06, LENGTH - 0.04, 0.10, frame)    # eave beam
        for z in (0.32, 0.82):
            B(a, LENGTH / 2, z, 0.045, POSTS_B[-1] - POSTS_B[0], 0.045, frame)   # guide rails
    # The roof: a barrel vault across, 8 strips, each the whole length.
    half, sag = (A1 - A0) / 2, RIDGE - EAVE
    R = (half ** 2 + sag ** 2) / (2 * sag)
    zc, th0 = RIDGE - R, math.asin(half / R)
    arc = [(0.5 + R * math.sin(t), zc + R * math.cos(t)) for t in np.linspace(-th0, th0, 9)]
    for (a0, z0), (a1, z1) in zip(arc, arc[1:]):
        am, zm = (a0 + a1) / 2 - 0.5, (z0 + z1) / 2 - zc
        so.quad(P(a0, 0.0, z0), V(a1 - a0, 0, z1 - z0), V(0, LENGTH, 0), roof, V(am, 0, zm))
        for b, d in ((0.0, 1), (LENGTH - 0.03, -1)):                       # the arched end fascias
            so.slab(P(a0, b, z0 + 0.012), V(a1 - a0, 0, z1 - z0), V(0, 0.03, 0), V(0, 0, -0.13), fascia)
        for b in (1.0, 2.0):                                               # capping bars over the sheets' joins
            so.slab(P(a0, b - 0.025, z0 + 0.004), V(a1 - a0, 0, z1 - z0), V(0, 0.05, 0), V(0, 0, 0.02), cap)
        for b in POSTS_B:                                                  # arched ribs under the roof
            so.slab(P(a0, b - 0.02, z0 - 0.005), V(a1 - a0, 0, z1 - z0), V(0, 0.04, 0), V(0, 0, -0.07), frame)
    for a in (A0, A1 - 0.03):                                              # fascia bands along the eaves
        so.slab(P(a, 0.0, EAVE - 0.16), V(0.03, 0, 0), V(0, LENGTH, 0), V(0, 0, 0.17), fascia)
    # A trolley sign hung in each end, under the arch.
    sign = so.material("tsh_sign", image=picture("trolley_sign", TROLLEY_SIGN,
                                                  {".": so.WHITE, "k": (30, 60, 120)}), grime=0.0)
    for b, d in ((POSTS_B[0], -1), (POSTS_B[-1], 1)):
        for k in (-1, 1):
            B(0.5 + k * 0.17, b, RIDGE - 0.32, 0.012, 0.012, 0.28, frame)  # its hangers
        bx, by, _ = P(0.5, b + d * 0.03)
        nx, ny, _ = P(0, d)
        notice((bx, by, RIDGE - 0.44), (nx, ny), 0.44, 0.30, sign)
        B(0.5, b + d * 0.015, RIDGE - 0.60, 0.46, 0.02, 0.32, so.material("tsh_signback", (60, 64, 66)))
    # Seven nested trolleys down the middle, handles towards b's far end.
    n, pitch, L, w = 7, 0.26, 0.86, 0.54
    bf = 0.30                                                              # the front trolley's nose
    be = bf + L + (n - 1) * pitch                                          # the last one's back
    a_l, a_r = 0.5 - w / 2, 0.5 + w / 2
    mesh_side = so.material("tsh_mesh", pattern=so.grid(WIRE, WIRE_DARK, int((be - bf) / 0.10), 4,
                                                         bar=0.30, border=0.02), grime=0.04)
    mesh_end = so.material("tsh_mesh_end", pattern=so.grid(WIRE, WIRE_DARK, 5, 4, bar=0.30, border=0.03), grime=0.04)
    zb, zt = 0.48, 0.98                                                    # the basket's floor and rim
    for a, d in ((a_l, -1), (a_r, 1)):                                     # the long sides: one through the nest
        so.quad(P(a, bf, zb), V(0, be - bf, 0), V(0, 0, zt - zb), mesh_side, V(d, 0, 0))
    so.quad(P(a_l, bf, zb), V(w, 0, 0), V(0, be - bf, 0), so.material("tsh_floor", WIRE_DARK), V(0, 0, 1))
    so.quad(P(a_l, bf, zb), V(w, 0, 0), V(0, 0, zt - zb), mesh_end, V(0, -1, 0))                 # the nose
    so.quad(P(a_l, be, zb), V(w, 0, 0), V(0, 0, zt - zb), mesh_end, V(0, 1, 0))                  # the last gate
    for a in (a_l, a_r):
        B(a, (bf + be) / 2, zt - 0.01, 0.025, be - bf, 0.025, wire)       # the rims
        B(a, (bf + be) / 2 + 0.05, 0.10, 0.03, be - bf - 0.10, 0.03, wire)   # the chassis rails
    for i in range(n):
        back = bf + L + i * pitch
        B(0.5, back, zt - 0.01, w, 0.02, 0.025, wire)                      # each basket's back rim
        for a in (a_l, a_r):
            so.slab(P(a - 0.012, back - 0.10, 0.10), V(0.024, 0, 0), V(0, 0.024, 0), V(0, 0.10, zt - 0.10), wire)
            B(a, back + 0.03, zt, 0.024, 0.024, 0.08, wire)                # the handle's uprights
        B(0.5, back + 0.03, zt + 0.08, w + 0.04, 0.035, 0.035, handle)     # the handle
        for a, bb in ((0.5 - 0.20, bf + 0.10 + i * pitch), (0.5 + 0.20, bf + 0.10 + i * pitch),
                      (a_l + 0.02, back - 0.08), (a_r - 0.02, back - 0.08)):
            B(a, bb, 0.0, 0.03, 0.08, 0.10, rubber)                        # castors
    # Collision: the posts and the nest of trolleys (a car or a player stops at them).
    geom = []
    for b in POSTS_B:
        for a in POSTS_A:
            x, y, _ = P(a - 0.04, b - 0.04)
            geom.append(("box", x, y, 0.0, x + 0.08, y + 0.08, EAVE))
    x0, y0, _ = P(a_l, bf)
    x1, y1, _ = P(a_r, be + 0.06)
    geom.append(("box", min(x0, x1), min(y0, y1), 0.0, max(x0, x1), max(y0, y1), 1.1))
    return {"geometry": geom}


def _see_through(m, see):
    """A material made `see` see-through (what is behind it shows), as townscape.glass."""
    nt = m.node_tree
    out = next(nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL")
    shader = out.inputs["Surface"].links[0].from_socket
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 1 - see
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(shader, mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


# --- bottle banks and the clothes bank -----------------------------------------------------------
def bottle_bank(colour):
    """A glass igloo: a dark skirt, a tapered drum, a domed top, a lifting knob; two
    apertures with black rubber flaps high on the dome, front (south-east, towards the
    camera) and back, and a white notice under the front one. (Apertures south and east
    with the notice between them read as a face.)"""
    body = so.material(f"bb_{colour}", BANK_COLOURS[colour], grime=0.12)
    skirt = so.material("bb_skirt", (58, 60, 60), grime=0.10)
    galv = so.material("bb_galv", GALV, grime=0.06)
    c = 0.5
    so.cylinder(c, c, 0.0, 0.48, 0.07, skirt, sides=16)
    so.cylinder(c, c, 0.07, 0.48, 0.59, body, sides=16, r2=0.44)         # the drum, to z 0.66
    so.sphere(c, c, 0.66, 0.44, body, segments=16, rings=10, squash_z=0.95)    # the dome, to z 1.08
    so.cylinder(c, c, 0.64, 0.447, 0.04, so.material(f"bb_{colour}_seam", tuple(int(v * 0.80) for v in BANK_COLOURS[colour])),
                sides=16)                                                  # the moulding's seam
    so.cylinder(c, c, 1.05, 0.022, 0.08, galv, sides=8)                    # the lifting knob's stem
    so.cylinder(c, c, 1.13, 0.055, 0.03, galv, sides=10)                   # and its cap
    collar = so.material("bb_collar", (44, 44, 46), grime=0.0)
    flap = so.material("bb_flap", (14, 14, 14), grime=0.0)
    for ang in (45, 225):                                                  # high on the dome, front (SE) and back
        dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        z_s = 0.97
        r_s = 0.44 * math.sqrt(1 - ((z_s - 0.66) / (0.44 * 0.95)) ** 2)   # the dome's radius there
        up = (z_s - 0.66) / (0.44 * 0.95) ** 2 / (r_s / 0.44 ** 2)        # its slope: the normal's rise
        nrm = np.array((dx, dy, up))
        disc((c + dx * (r_s + 0.010), c + dy * (r_s + 0.010), z_s), nrm, 0.115, collar)
        disc((c + dx * (r_s + 0.016), c + dy * (r_s + 0.016), z_s + 0.003), nrm, 0.080, flap)
    img = picture(f"bank_notice_{colour}", BANK_NOTICE,
                  {"w": NOTICE, "k": (90, 92, 92), "c": BOTTLE_TINT[colour]})
    na = math.radians(72)                                                  # off-centre, towards the south
    nx, ny, r_n = math.cos(na), math.sin(na), 0.478
    notice((c + nx * r_n, c + ny * r_n, 0.32), (nx, ny), 0.26, 0.34, so.material(f"bb_notice_{colour}", image=img, grime=0.04))
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, 0.48, 1.16)]}


def clothes_bank():
    """A clothes bank, its front (the drum chute) south: a tall blue steel box on a
    plinth, a lid over the edge, white notices on the front and both sides, an emptying door
    at the back."""
    blue = so.material("cb_blue", CLOTHES_BLUE, grime=0.12)
    dark = so.material("cb_dark", (70, 74, 78), grime=0.08)
    c, w, d, h = 0.5, 0.90, 0.76, 1.86
    yf = c + d / 2                                                         # the front face
    so.box(c, c, 0.0, w - 0.06, d - 0.06, 0.06, so.material("cb_plinth", (40, 42, 44)))
    so.box(c, c, 0.06, w, d, h - 0.06, blue)
    so.box(c, c + 0.01, h, w + 0.04, d + 0.06, 0.05, blue)                 # the lid, over the front a little
    so.slab((c - w / 2 - 0.02, c + d / 2 + 0.04, h + 0.05), (w + 0.04, 0, 0), (0, -(d + 0.06), 0.06),
            (0, 0, 0.02), blue)                                            # its slope to the back
    # The chute: a steel drum hopper in a frame, its handle.
    so.box(c, yf + 0.010, 0.98, 0.64, 0.02, 0.46, dark)                    # the frame
    so.slab((c - 0.28, yf + 0.02, 1.02), (0.56, 0, 0), (0, 0.10, 0.14), (0, 0, 0.24),
            so.material("cb_hopper", (128, 132, 136), grime=0.10))          # the drum's face, leaning out
    so.box(c, yf + 0.14, 1.30, 0.40, 0.03, 0.03, so.material("cb_handle", RUBBER))
    so.panel(c, yf + 0.021, 1.39, 0.56, 0.03, "S", so.material("cb_slot", (12, 12, 14), grime=0.0))   # the dark gap
    front = picture("clothes_front", CLOTHES_FRONT, {"w": NOTICE, "k": (90, 92, 92), "b": CLOTHES_BLUE})
    so.panel(c, yf, 1.48, 0.70, 0.30, "S", so.material("cb_front", image=front, grime=0.04))
    so.panel(c, c - d / 2, 0.16, 0.72, 1.56, "N", so.material("cb_door", pattern=so.board((24, 50, 108), CLOTHES_BLUE, 0.03),
                                                              grime=0.10))   # the emptying door at the back
    so.panel(c + 0.26, c - d / 2, 0.95, 0.05, 0.08, "N", so.material("cb_lock", (150, 154, 156)), out=0.008)
    side = picture("clothes_side", CLOTHES_SIDE, {"w": NOTICE, "k": (90, 92, 92), "r": (204, 40, 52)})
    side_m = so.material("cb_side", image=side, grime=0.04)
    so.panel(c + w / 2, c, 0.70, 0.46, 0.56, "E", side_m)
    so.panel(c - w / 2, c, 0.70, 0.46, 0.56, "W", side_m)
    return {"geometry": [("box", c - w / 2, c - d / 2, 0.0, c + w / 2, yf + 0.12, h + 0.08)]}


slot = so.slot
cp = [slot(f"trolley_shelter_NS_0{g}", trolley_shelter, ("NS",), None, (0, g)) for g in range(3)]
cp += [slot(f"trolley_shelter_EW_{g}0", trolley_shelter, ("EW",), None, (g, 0)) for g in range(3)]
cp += [slot(f"bottle_bank_{k}", bottle_bank, (k,)) for k in BANK_COLOURS]
cp += [slot(f"clothes_bank_{f}", clothes_bank, (), f) for f in so.FACINGS]
so.SHEETS[SHEET] = cp + [slot("empty")] * (-len(cp) % 8)

if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    so.render_sheet(SHEET, set(args))
