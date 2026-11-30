"""Garden buildings of an English back garden (late 1980s-1990s), rendered at the game's
camera (street_objects.py's), as its sheets are.

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b -P garden_structures.py -- [slot ...]
    python street_sheet.py garden_uk_02          (the sheet, its depth picture and geometry)
    python garden_structures.py --preview        (the Knoxmap venv's Python: pictures on garden
                                                  grass, asset_creator/build/preview/garden/)

garden_uk_02: two placed (not enterable) garden buildings, multi-square furniture, each
2 squares wide and 3 long, each built whole and then each square's piece cut out
(street_objects.piece(), as the trolley shelter in car_park_objects.py):
- a garden shed: the 6' x 8' pent shed of every 1990s garden, stretched a little to its
  2 x 3 squares (1.72 x 2.76 m of walls, 2.1 m to the roof's high front edge): shiplap
  treated softwood in a faded red-cedar stain (each board a slightly different tone, the
  shadow under each lap, damp darkening at the foot, a drip stain under the window sill),
  weathered grey-green mineral felt with a timber batten down each edge, stained fascia
  and barge boards, corner trims; on the high front (long) side a ledged-and-braced door
  of vertical boards on black T-hinges, a hasp and padlock, and a small fixed four-pane
  window beside it; on an old grey concrete pad, grimy at its edges. Solid.
- an aluminium greenhouse: the classic 6' x 8' plain aluminium frame (1.84 x 2.84 m
  here, 1.5 m eaves, 2.2 m ridge) in dull mill finish, horticultural glass (mostly
  see-through, a little green-grey tint, a sheen across it, less on the far panes seen
  through the near ones), glazing bars and a mid rail, an apex roof (ridge along the
  long axis) with a roof vent propped open, gutters, a sliding door on its front short
  end; inside, a slab path between gravel borders, cream grow-bags (pillowed, compost
  round the planting holes) along both sides with tomato plants tied to canes, slatted
  staging with pots at the back of one side, a green plastic watering can. Glass is cut
  by the pieces as everything else; its pixels are part see-through in the sprite (as
  the trolley shelter's roof), their depth the glass's.

Orientations:
- NS: the long axis along the map's y axis (2 squares in x, 3 in y); the shed's door on
  its east long side, the greenhouse's sliding door on its south end.
- EW: the long axis along x (3 squares in x, 2 in y); the shed's door on its south long
  side, the greenhouse's door on its east end. EW is NS reflected in the x = y diagonal
  (as the trolley shelter), so the sides the camera sees stay the same.
- door-away (slots 24-47): each mirrored across its footprint so the door is on the side
  the camera does not see: the shed NS door W (a -> 2 - a: the low back wall faces east),
  shed EW door N, greenhouse NS door N (b -> 3 - b: the plain gable faces south),
  greenhouse EW door W. The same footprint and squares as the door-facing versions.

Slots (8 a row; grid = the piece's square (x, y) in the object's footprint, from its
north-west square; a piece name's last two digits are its grid). Each block of six is
one object in one orientation, its pieces in this grid order:
  NS (2 x 3): (0, 0) (1, 0) (0, 1) (1, 1) (0, 2) (1, 2)
  EW (3 x 2): (0, 0) (1, 0) (2, 0) (0, 1) (1, 1) (2, 1)
  slots    object       orientation  door  names
   0-5     garden shed  NS           E     garden_shed_NS_<gx><gy>
   6-11    garden shed  EW           S     garden_shed_EW_<gx><gy>
  12-17    greenhouse   NS           S     greenhouse_NS_<gx><gy>
  18-23    greenhouse   EW           E     greenhouse_EW_<gx><gy>
  24-29    garden shed  NS           W     garden_shed_NS_doorW_<gx><gy>
  30-35    garden shed  EW           N     garden_shed_EW_doorN_<gx><gy>
  36-41    greenhouse   NS           N     greenhouse_NS_doorN_<gx><gy>
  42-47    greenhouse   EW           W     greenhouse_EW_doorW_<gx><gy>
e.g. slot 27 = garden_shed_NS_doorW_11 (NS grid (1, 1)), slot 44 = greenhouse_EW_doorW_20.

Pieces are cut at the squares' edges, so every material that varies over a surface
(grime, wood grain, glass sheen) is drawn from each point's place in the WHOLE object
(a UV layer "wxy" baked before the cut, which the cut interpolates), not the piece's own
coordinates: the pieces meet without a seam.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHEET = "garden_uk_02"
NS_GRID = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
EW_GRID = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]


# --- preview (ordinary Python: numpy, PIL) -------------------------------------------------------
def preview() -> int:
    """Each object put together from its pieces on garden grass, both orientations, at 1x
    and 3x, and every sprite alone on a grass square: build/preview/garden/."""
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
    nat = sheet_file("blends_natural_uk_01.png")
    grass = [Image.fromarray(F.sheet_tile(nat, i), "RGBA") for i in (16, 21, 22, 23)]
    rng = np.random.default_rng(3)

    def scene(things, n_x, n_y, name):
        """things {(x, y): sprite name} on grass n_x x n_y squares, drawn back to front as the game does."""
        ox = (n_y - 1) * 64
        w, h = (n_x + n_y) * 64, (n_x + n_y) * 32 + 192
        img = Image.new("RGBA", (w, h), (40, 40, 40, 255))
        cells = sorted(((x, y) for x in range(n_x) for y in range(n_y)), key=lambda p: (p[0] + p[1], p[0]))
        for x, y in cells:
            img.alpha_composite(grass[rng.integers(len(grass))], ((x - y) * 64 + ox, (x + y) * 32))
        for x, y in cells:
            if (x, y) in things and things[(x, y)] in tiles:
                img.alpha_composite(tiles[things[(x, y)]], ((x - y) * 64 + ox, (x + y) * 32))
        img.save(os.path.join(out, name + ".png"))
        img.resize((img.width * 3, img.height * 3), Image.NEAREST).save(os.path.join(out, name + "_x3.png"))

    names = [e["name"] for e in slots if e["name"] in tiles]
    rows = -(-len(names) // 8)
    sheet = Image.new("RGBA", (8 * 128, rows * 256), (40, 40, 40, 255))
    for i, nm in enumerate(names):
        cell = Image.new("RGBA", (128, 256), (0, 0, 0, 0))
        cell.alpha_composite(grass[0])
        cell.alpha_composite(tiles[nm])
        sheet.alpha_composite(cell, ((i % 8) * 128, (i // 8) * 256))
    sheet.save(os.path.join(out, "sprites.png"))
    sheet.resize((sheet.width * 3, sheet.height * 3), Image.NEAREST).save(os.path.join(out, "sprites_x3.png"))
    for key in ("garden_shed_NS", "garden_shed_EW", "greenhouse_NS", "greenhouse_EW", "garden_shed_NS_doorW",
                "garden_shed_EW_doorN", "greenhouse_NS_doorN", "greenhouse_EW_doorW"):
        ns = "_NS" in key
        scene({(1 + gx, 1 + gy): f"{key}_{gx}{gy}" for gx, gy in (NS_GRID if ns else EW_GRID)},
              4 if ns else 5, 5 if ns else 4, key)
    # A garden: both buildings each way, side by side (and, garden_away, their door-away versions).
    for name, sfx in (("garden", ("", "", "", "")), ("garden_away", ("_doorW", "_doorN", "_doorN", "_doorW"))):
        both = {}
        for (ox, oy), key in (((1, 1), "garden_shed_NS" + sfx[0]), ((4, 1), "greenhouse_NS" + sfx[2]),
                              ((1, 5), "greenhouse_EW" + sfx[3]), ((5, 5), "garden_shed_EW" + sfx[1])):
            grid = NS_GRID if "_NS" in key else EW_GRID
            both.update({(ox + gx, oy + gy): f"{key}_{gx}{gy}" for gx, gy in grid})
        scene(both, 9, 8, name)
    print("wrote", out)
    return 0


if __name__ == "__main__" and "--preview" in sys.argv:
    sys.exit(preview())

import bpy  # noqa: E402

sys.path.insert(0, HERE)
import street_objects as so  # noqa: E402

STAIN = (144, 90, 60)               # red-cedar shed stain (the late-80s favourite), a few summers faded
STAIN_TRIM = (113, 68, 45)          # the same stain on the trims: a second coat, darker
FELT_GREEN = (80, 90, 78)           # green mineral felt, weathered grey (vanilla roofs ~(73, 79, 72))
CONCRETE = (138, 136, 128)          # an old concrete pad: grey, grimy, not a white outline
ALU = (160, 164, 165)               # plain mill-finish aluminium, dulled
ALU_DARK = (128, 132, 133)          # the gutters, the door's handle
GLASS_TINT = (150, 172, 164)        # horticultural glass: green-grey
GLASS_SHEEN = (206, 216, 214)
SOIL = (96, 80, 62)
GRAVEL = (112, 102, 88)
LEAF = (60, 100, 46)
TOMATO_RED = (198, 44, 30)
CANE = (196, 168, 112)
TERRACOTTA = (184, 98, 62)
BAG = (170, 166, 150)               # a grow-bag's polythene: cream, a season's grime (~190 lit on top)
BAG_GREEN = (58, 104, 62)
COMPOST = (54, 40, 30)
CAN_GREEN = (70, 105, 70)           # a green plastic watering can, sun-faded


# --- node helpers (patterns drawn from each point's place in the whole object) -------------------
def _link(nt, x, socket):
    if isinstance(x, (int, float)):
        socket.default_value = x
    else:
        nt.links.new(x, socket)


def _m(nt, op, a, b=0.0, c=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    _link(nt, a, n.inputs[0])
    _link(nt, b, n.inputs[1])
    if c is not None:
        _link(nt, c, n.inputs[2])
    return n.outputs[0]


def _rgb(nt, c):
    n = nt.nodes.new("ShaderNodeRGB")
    n.outputs[0].default_value = so.lin(c)
    return n.outputs[0]


def _mix(nt, fac, c1, c2, blend="MIX"):
    n = nt.nodes.new("ShaderNodeMixRGB")
    n.blend_type = blend
    _link(nt, fac, n.inputs["Fac"])
    for s, c in (("Color1", c1), ("Color2", c2)):
        if isinstance(c, tuple):
            n.inputs[s].default_value = so.lin(c)
        else:
            nt.links.new(c, n.inputs[s])
    return n.outputs["Color"]


def _scale(nt, col, f):
    """A colour times f (a socket or number), all three channels."""
    return _mix(nt, 1.0, col, _gray(nt, f), "MULTIPLY")


def _gray(nt, f):
    n = nt.nodes.new("ShaderNodeCombineXYZ")
    for i in range(3):
        _link(nt, f, n.inputs[i])
    return n.outputs[0]


def _wpos(nt):
    """Map x, y of the point in the whole object (the "wxy" UVs) and its height z (m)."""
    uvm = nt.nodes.new("ShaderNodeUVMap")
    uvm.uv_map = "wxy"
    s1 = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uvm.outputs["UV"], s1.inputs[0])
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    s2 = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], s2.inputs[0])
    return s1.outputs["X"], s1.outputs["Y"], _m(nt, "DIVIDE", s2.outputs["Z"], so.SQUASH)


def _noise(nt, x, y, z, scale, stretch=(1, 1, 1), detail=2.0):
    c = nt.nodes.new("ShaderNodeCombineXYZ")
    for i, (s, k) in enumerate(zip((x, y, z), stretch)):
        _link(nt, _m(nt, "MULTIPLY", s, k), c.inputs[i])
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    nt.links.new(c.outputs[0], n.inputs["Vector"])
    return n.outputs["Fac"]


def _range(nt, v, lo, hi, flo=0.3, fhi=0.7):
    n = nt.nodes.new("ShaderNodeMapRange")
    _link(nt, v, n.inputs["Value"])
    n.inputs["From Min"].default_value = flo
    n.inputs["From Max"].default_value = fhi
    n.inputs["To Min"].default_value = lo
    n.inputs["To Max"].default_value = hi
    return n.outputs[0]


def _grimed(nt, col, amount=0.08, scale=5.0):
    x, y, z = _wpos(nt)
    return _scale(nt, col, _range(nt, _noise(nt, x, y, z, scale), 1 - amount, 1 + amount / 2))


def p_plain(colour, grime=0.08, scale=5.0):
    def build(nt):
        return _grimed(nt, _rgb(nt, colour), grime, scale)
    return build


def _damp(nt, x, y, z, foot=0.07, rise=0.45, dark=0.50):
    """Damp and splash-back at a timber wall's foot: `dark` at `foot`, nothing by `rise` up,
    the tide line ragged (a noise lifts and drops it)."""
    zz = _m(nt, "ADD", z, _m(nt, "MULTIPLY", _m(nt, "SUBTRACT", _noise(nt, x, y, z, 6.0), 0.5), 0.22))
    t = _range(nt, zz, 0.0, 1.0, foot, rise)
    return _m(nt, "ADD", dark, _m(nt, "MULTIPLY", 1.0 - dark, _m(nt, "SQRT", t)))   # darkest right at the foot


def _drip(nt, x, y, z, drip):
    """A faint stain run down the wall under a window sill: drip = (along axis "x"/"y", b0,
    b1 along it, a_wall across, z_top), darkest under the sill, fading over 0.45 m, streaky."""
    ax, b0, b1, a_wall, z_top = drip
    along, across = (x, y) if ax == "x" else (y, x)
    inside = _m(nt, "MULTIPLY", _m(nt, "GREATER_THAN", along, b0), _m(nt, "LESS_THAN", along, b1))
    inside = _m(nt, "MULTIPLY", inside, _m(nt, "LESS_THAN", _m(nt, "ABSOLUTE", _m(nt, "SUBTRACT", across, a_wall)), 0.03))
    below = _m(nt, "SUBTRACT", z_top, z)
    fade = _m(nt, "MULTIPLY", _range(nt, below, 1.0, 0.0, 0.0, 0.55), _m(nt, "GREATER_THAN", below, 0.0))
    streak = _range(nt, _noise(nt, x, y, z, 4.0, (40, 40, 1.5)), 0.3, 1.0, 0.35, 0.65)
    return _m(nt, "SUBTRACT", 1.0, _m(nt, "MULTIPLY", _m(nt, "MULTIPLY", inside, fade), _m(nt, "MULTIPLY", streak, 0.30)))


def p_shiplap(colour, board=0.125, drip=None):
    """Horizontal shiplap: each board a little different, the shadow under each board's lip,
    the grain along the boards, damp darkening at the foot, a drip stain under the sill."""
    def build(nt):
        x, y, z = _wpos(nt)
        t = _m(nt, "DIVIDE", z, board)
        k = _m(nt, "FLOOR", t)
        f = _m(nt, "SUBTRACT", t, k)
        wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        wn.noise_dimensions = "1D"
        nt.links.new(k, wn.inputs["W"])
        tone = _range(nt, wn.outputs["Value"], 0.90, 1.07, 0.0, 1.0)
        shadow = _m(nt, "GREATER_THAN", f, 0.80)                         # under the next board's lip
        lip = _m(nt, "LESS_THAN", f, 0.14)                               # the lip's rounded face, catching light
        shade = _m(nt, "ADD", _m(nt, "MULTIPLY", shadow, -0.30), _m(nt, "MULTIPLY", lip, 0.07))
        grain = _range(nt, _noise(nt, x, y, z, 3.0, (1, 1, 30)), 0.93, 1.05)
        weather = _range(nt, _noise(nt, x, y, z, 1.6), 0.90, 1.04)       # sun and rain, unevenly
        fac = _m(nt, "MULTIPLY", _m(nt, "MULTIPLY", _m(nt, "ADD", tone, shade), grain), _damp(nt, x, y, z))
        fac = _m(nt, "MULTIPLY", fac, weather)
        if drip is not None:
            fac = _m(nt, "MULTIPLY", fac, _drip(nt, x, y, z, drip))
        return _scale(nt, _rgb(nt, colour), fac)
    return build


def p_wood(colour, damp=False):
    """Sawn timber: the grain's streaks, a little tone (`damp`: darker at the foot)."""
    def build(nt):
        x, y, z = _wpos(nt)
        grain = _range(nt, _noise(nt, x, y, z, 3.0, (8, 8, 8)), 0.90, 1.05)
        if damp:
            grain = _m(nt, "MULTIPLY", grain, _damp(nt, x, y, z))
        return _scale(nt, _rgb(nt, colour), grain)
    return build


def p_pad(colour, rect, joint_along, size=0.9, joint=0.02):
    """An old concrete pad (rect = map x0, y0, x1, y1): slab joints, grime and moss creeping
    in from its edges, its sides darker still."""
    x0, y0, x1, y1 = rect

    def build(nt):
        x, y, z = _wpos(nt)
        a = y if joint_along == "y" else x
        f = _m(nt, "FRACT", _m(nt, "DIVIDE", a, size))
        j = _m(nt, "LESS_THAN", f, joint / size)
        tone = _range(nt, _noise(nt, x, y, z, 4.0), 0.92, 1.05)
        d = _m(nt, "MINIMUM", _m(nt, "MINIMUM", _m(nt, "SUBTRACT", x, x0), _m(nt, "SUBTRACT", x1, x)),
               _m(nt, "MINIMUM", _m(nt, "SUBTRACT", y, y0), _m(nt, "SUBTRACT", y1, y)))
        d = _m(nt, "ADD", d, _m(nt, "MULTIPLY", _m(nt, "SUBTRACT", _noise(nt, x, y, z, 14.0), 0.5), 0.05))
        edge = _range(nt, d, 0.70, 1.0, 0.0, 0.11)                      # grime in from the edge
        side = _m(nt, "SUBTRACT", 1.0, _m(nt, "MULTIPLY", _m(nt, "LESS_THAN", z, 0.06), 0.10))
        fac = _m(nt, "MULTIPLY", _m(nt, "MULTIPLY", tone, edge), side)
        fac = _m(nt, "MULTIPLY", fac, _m(nt, "SUBTRACT", 1.0, _m(nt, "MULTIPLY", j, 0.25)))
        moss = _m(nt, "MULTIPLY", _range(nt, d, 0.35, 0.0, 0.0, 0.05), _range(nt, _noise(nt, x, y, z, 9.0), 0.0, 1.0))
        col = _mix(nt, moss, _rgb(nt, colour), (92, 100, 76))
        return _scale(nt, col, fac)
    return build


def p_alu(colour, grime=0.05):
    """Mill-finish aluminium: dull, its east faces and tops toned down on top of the flat
    light (the light alone left a pale bar pale on every face: a white wireframe)."""
    def build(nt):
        x, y, z = _wpos(nt)
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        s = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Normal"], s.inputs[0])
        east = _m(nt, "MAXIMUM", s.outputs["X"], 0.0)
        top = _m(nt, "MAXIMUM", s.outputs["Z"], 0.0)
        f = _m(nt, "SUBTRACT", 1.0, _m(nt, "ADD", _m(nt, "MULTIPLY", _m(nt, "MULTIPLY", east, east), 0.05),
                                         _m(nt, "MULTIPLY", _m(nt, "MULTIPLY", top, top), 0.10)))
        f = _m(nt, "MULTIPLY", f, _range(nt, _noise(nt, x, y, z, 5.0), 1 - grime, 1 + grime / 2))
        return _scale(nt, _rgb(nt, colour), f)
    return build


def p_growbag(holes, band=(0.035, 0.062), r=0.085):
    """A grow-bag's cream polythene: a printed green band round its sides, a planting hole
    of compost at each of `holes` (map x, y), the compost smeared round each and specks of
    it about the top."""
    def build(nt):
        x, y, z = _wpos(nt)
        p = nt.nodes.new("ShaderNodeCombineXYZ")
        _link(nt, x, p.inputs[0])
        _link(nt, y, p.inputs[1])
        d = None
        for hx, hy in holes:
            v = nt.nodes.new("ShaderNodeVectorMath")
            v.operation = "DISTANCE"
            nt.links.new(p.outputs[0], v.inputs[0])
            v.inputs[1].default_value = (hx, hy, 0.0)
            d = v.outputs["Value"] if d is None else _m(nt, "MINIMUM", d, v.outputs["Value"])
        jit = _m(nt, "MULTIPLY", _m(nt, "SUBTRACT", _noise(nt, x, y, z, 30.0), 0.5), 0.05)
        d = _m(nt, "ADD", d, jit)
        hole = _m(nt, "LESS_THAN", d, r)
        smear = _m(nt, "MULTIPLY", _range(nt, d, 0.85, 0.0, r, r + 0.07),
                   _range(nt, _noise(nt, x, y, z, 16.0), 0.25, 1.0, 0.35, 0.65))
        speck = _m(nt, "MULTIPLY", _m(nt, "GREATER_THAN", _noise(nt, x, y, z, 70.0, detail=0.0), 0.68), 0.5)
        in_band = _m(nt, "MULTIPLY", _m(nt, "GREATER_THAN", z, band[0]), _m(nt, "LESS_THAN", z, band[1]))
        col = _mix(nt, in_band, _rgb(nt, BAG), _rgb(nt, BAG_GREEN))
        col = _mix(nt, _m(nt, "MAXIMUM", smear, speck), col, (118, 98, 76))
        col = _mix(nt, hole, col, _rgb(nt, COMPOST))
        return _scale(nt, col, _range(nt, _noise(nt, x, y, z, 6.0), 0.90, 1.04))
    return build


def p_vboards(colour, n, groove=0.10):
    """Vertical boards across a face's u (a door): n boards, a dark groove between each."""
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        s = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["UV"], s.inputs[0])
        t = _m(nt, "MULTIPLY", s.outputs["X"], n)
        k = _m(nt, "FLOOR", t)
        f = _m(nt, "SUBTRACT", t, k)
        wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        wn.noise_dimensions = "1D"
        nt.links.new(_m(nt, "ADD", k, 17.0), wn.inputs["W"])
        tone = _range(nt, wn.outputs["Value"], 0.90, 1.06, 0.0, 1.0)
        g = _m(nt, "LESS_THAN", f, groove)
        x, y, z = _wpos(nt)
        grain = _range(nt, _noise(nt, x, y, z, 3.0, (30, 30, 1)), 0.93, 1.05)
        fac = _m(nt, "MULTIPLY", _m(nt, "MULTIPLY", tone, grain), _m(nt, "SUBTRACT", 1.0, _m(nt, "MULTIPLY", g, 0.35)))
        fac = _m(nt, "MULTIPLY", fac, _damp(nt, x, y, z))
        return _scale(nt, _rgb(nt, colour), fac)
    return build


def p_felt(colour, across, laps):
    """Mineral felt: fine granules, a lap line (a darker edge, a light bead) at each of `laps`
    (map metres across the roof: along `across`, map x or y)."""
    def build(nt):
        x, y, z = _wpos(nt)
        a = x if across == "x" else y
        speck = _range(nt, _noise(nt, x, y, z, 90.0, detail=0.0), 0.82, 1.14, 0.35, 0.65)
        blotch = _range(nt, _noise(nt, x, y, z, 2.5), 0.90, 1.06)
        fac = _m(nt, "MULTIPLY", speck, blotch)
        for lap in laps:
            d = _m(nt, "SUBTRACT", a, lap)
            dark = _m(nt, "MULTIPLY", _m(nt, "LESS_THAN", _m(nt, "ABSOLUTE", _m(nt, "SUBTRACT", d, 0.02)), 0.02), -0.28)
            fac = _m(nt, "ADD", fac, dark)
        return _scale(nt, _rgb(nt, colour), fac)
    return build


def p_slabs(colour, along, size=0.6, joint=0.025):
    """Paving slabs in a row along map `along` (x or y), joints every `size`."""
    def build(nt):
        x, y, z = _wpos(nt)
        a = y if along == "y" else x
        f = _m(nt, "FRACT", _m(nt, "DIVIDE", a, size))
        j = _m(nt, "LESS_THAN", f, joint / size)
        tone = _range(nt, _noise(nt, x, y, z, 4.0), 0.92, 1.05)
        fac = _m(nt, "MULTIPLY", tone, _m(nt, "SUBTRACT", 1.0, _m(nt, "MULTIPLY", j, 0.30)))
        return _scale(nt, _rgb(nt, colour), fac)
    return build


def p_gravel(colour):
    def build(nt):
        x, y, z = _wpos(nt)
        s = _range(nt, _noise(nt, x, y, z, 60.0, detail=0.0), 0.72, 1.20, 0.30, 0.70)
        return _scale(nt, _rgb(nt, colour), s)
    return build


def p_leaf(colour):
    """Tomato foliage: mottled, the veins' lighter green in places."""
    def build(nt):
        x, y, z = _wpos(nt)
        n1 = _noise(nt, x, y, z, 24.0, detail=1.0)
        col = _mix(nt, _range(nt, n1, 0.0, 1.0, 0.45, 0.70), _rgb(nt, colour),
                   tuple(min(255, int(v * 1.35)) for v in colour))
        return _scale(nt, col, _range(nt, _noise(nt, x, y, z, 9.0), 0.78, 1.08))
    return build


def p_window_glass():
    """A shed's window seen from outside: dark, a pale sky reflection across it diagonally."""
    def build(nt):
        x, y, z = _wpos(nt)
        t = _m(nt, "FRACT", _m(nt, "DIVIDE", _m(nt, "ADD", _m(nt, "ADD", x, y), _m(nt, "MULTIPLY", z, 1.4)), 0.9))
        streak = _m(nt, "MULTIPLY", _m(nt, "GREATER_THAN", t, 0.18), _m(nt, "LESS_THAN", t, 0.42))
        return _mix(nt, _m(nt, "MULTIPLY", streak, 0.55), (52, 60, 64), (150, 164, 170))
    return build


def mat(name, colour=None, pattern=None, grime=0.08, image=None):
    """A flat-lit material (so.material) whose grime is drawn in the whole object's frame."""
    if image is not None:
        return so.material(name, image=image, grime=0.0)
    return so.material(name, pattern=pattern or p_plain(colour, grime), grime=0.0)


def glass(name, ns, roof=False, see=0.80, sheen_see=0.42, tint=GLASS_TINT, cap=1.0, far=0.30):
    """Horticultural glass: `see` of what is behind shows through, the green-grey tint over
    the rest. Some panes catch the sky (paler, less see-through: down to `sheen_see`), each
    pane on its own as real glass does, the panes higher up a little more; the roof's catch
    more. A pane is found from the point's place in the whole object (the glazing bars'
    spacing): the same pane in every piece. The sheen is at most `cap`, and a pane seen
    from behind (the far side, the far gable: seen through the near glass) keeps only `far`
    of it, so two layers of glass do not go milky."""
    m = bpy.data.materials.new(name)
    m["glass"] = 1
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    x, y, z = _wpos(nt)
    along, across = (y, x) if ns else (x, y)
    ia = _m(nt, "FLOOR", _m(nt, "DIVIDE", _m(nt, "SUBTRACT", along, GB0), (GB1 - GB0) / G_BAYS))
    if roof:
        ic, iz = _m(nt, "GREATER_THAN", across, 1.0), 7.0
    else:
        ic = _m(nt, "FLOOR", _m(nt, "DIVIDE", _m(nt, "SUBTRACT", across, GA0), 0.46))
        iz = _m(nt, "FLOOR", _m(nt, "DIVIDE", _m(nt, "SUBTRACT", z, G_FOOT), 0.67))
    vec = nt.nodes.new("ShaderNodeCombineXYZ")
    for i, v in enumerate((ia, ic, iz)):
        _link(nt, v, vec.inputs[i])
    wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
    wn.noise_dimensions = "3D"
    nt.links.new(vec.outputs[0], wn.inputs["Vector"])
    r = wn.outputs["Value"]
    catch = _m(nt, "GREATER_THAN", r, 0.45 if roof else 0.62)                 # this pane catches the sky
    high = _m(nt, "MULTIPLY", z, 0.10)                                         # higher panes a little more
    s = _m(nt, "MINIMUM", _m(nt, "ADD", _m(nt, "ADD", _m(nt, "MULTIPLY", catch, _range(nt, r, 0.55, 0.85, 0.6, 1.0)),
                                                       high), 0.12 if roof else 0.0), cap)
    back = nt.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"]
    s = _m(nt, "MULTIPLY", s, _m(nt, "SUBTRACT", 1.0, _m(nt, "MULTIPLY", back, 1.0 - far)))
    col = _mix(nt, s, _rgb(nt, tint), _rgb(nt, GLASS_SHEEN))
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(so._flat_light(nt, col), em.inputs["Color"])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(_m(nt, "ADD", 1 - see, _m(nt, "MULTIPLY", s, see - sheen_see)), mix.inputs["Fac"])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


OVERLAP = 0.03                      # m: a piece's opaque parts run this far past its east and south edges


def piece_overlap(grid, geom):
    """street_objects.piece(), but each piece's opaque parts run OVERLAP past its square's
    east and south edges, under the neighbour there (drawn after it, nearer the camera):
    cut exactly, the two antialiased edges of a cut each let a little of what is behind
    through, and a wall showed a faint line at every cut. Glass is cut exactly (two panes
    over each other would show a line of their own); the collision shapes too."""
    import bmesh
    from mathutils import Matrix, Vector
    bpy.context.view_layer.update()
    for o in so.PARTS:
        o.data.transform(o.matrix_world)
        o.matrix_world = Matrix.Identity(4)
    xs = [v.co.x for o in so.PARTS for v in o.data.vertices]
    ys = [-v.co.y for o in so.PARTS for v in o.data.vertices]
    fx, fy = math.floor(min(xs) + 0.05), math.floor(min(ys) + 0.05)
    dx, dy = -(fx + grid[0]), -(fy + grid[1])
    eps = 1e-4
    for o in list(so.PARTS):
        me = o.data
        me.transform(Matrix.Translation((dx, -dy, 0)))
        is_glass = bool(me.materials and me.materials[0].get("glass"))
        hi = 1.0 if is_glass else 1.0 + OVERLAP
        vx = [v.co.x for v in me.vertices]
        vy = [-v.co.y for v in me.vertices]
        if max(vx) <= eps or min(vx) >= hi - eps or max(vy) <= eps or min(vy) >= hi - eps:
            so.PARTS.remove(o)
            bpy.data.objects.remove(o)
            continue
        if min(vx) >= -eps and max(vx) <= hi + eps and min(vy) >= -eps and max(vy) <= hi + eps:
            continue
        planes = [((0, 0, 0), (-1, 0, 0)), ((hi, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((0, -hi, 0), (0, -1, 0))]
        bm = bmesh.new()
        bm.from_mesh(me)
        for co, no in planes:
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=Vector(co),
                                   plane_no=Vector(no), clear_outer=True, dist=eps)
        bm.to_mesh(me)
        bm.free()
        me.update()
    out = []
    for g in geom:
        _, x0, y0, z0, x1, y1, z1 = g
        x0, x1 = sorted((x0 + dx, x1 + dx))
        y0, y1 = sorted((y0 + dy, y1 + dy))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, 1), min(y1, 1)
        if x1 - x0 > 0.01 and y1 - y0 > 0.01:
            out.append(("box", x0, y0, z0, x1, y1, z1))
    return out


def bake_wxy():
    """Each part's every corner: its map x, y in the whole object, as the UV layer "wxy" (the
    piece cut interpolates it), the first UV layer kept for rendering."""
    bpy.context.view_layer.update()
    for o in so.PARTS:
        me, mw = o.data, o.matrix_world
        first = me.uv_layers[0].name if len(me.uv_layers) else None
        lay = me.uv_layers.new(name="wxy")
        for loop in me.loops:
            co = mw @ me.vertices[loop.vertex_index].co
            lay.data[loop.index].uv = (co.x, -co.y)
        if first is not None:
            me.uv_layers[first].active = True
            me.uv_layers[first].active_render = True


# --- the frame: (a, b) across and along the object -----------------------------------------------
class Frame:
    """a across the object (0..2), b along it (0..3), z up. NS: a = map x, b = map y; EW:
    a = map y, b = map x (a reflection in x = y, as the trolley shelter's). `flip_a` /
    `flip_b` mirror the object across its footprint (a -> 2 - a, b -> 3 - b): the door-away
    versions, the door on the side the camera does not see."""

    def __init__(self, run, flip_a=False, flip_b=False):
        self.ns = run == "NS"
        self.fa, self.fb = flip_a, flip_b

    def P(self, a, b, z=0.0):
        a, b = (2.0 - a if self.fa else a), (3.0 - b if self.fb else b)
        return (a, b, z) if self.ns else (b, a, z)

    def V(self, a, b, z=0.0):
        a, b = (-a if self.fa else a), (-b if self.fb else b)
        return (a, b, z) if self.ns else (b, a, z)

    def axes(self):
        """The map axes ("x"/"y") of a and b."""
        return ("x", "y") if self.ns else ("y", "x")

    def box(self, a, b, z0, sa, sb, sz, m):
        x, y, _ = self.P(a, b)
        sx, sy, _ = self.V(sa, sb)
        return so.box(x, y, z0, abs(sx), abs(sy), sz, m)

    def slab(self, p, u, v, w, m):
        return so.slab(self.P(*p), self.V(*u), self.V(*v), self.V(*w), m)

    def quad(self, p, u, v, m, normal, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
        return so.quad(self.P(*p), self.V(*u), self.V(*v), m, self.V(*normal), uv)

    def poly(self, pts, m, inside):
        """A flat polygon through (a, b, z) points, its front away from `inside`."""
        verts = [self.P(*p) for p in pts]
        f = so._outward(verts, list(range(len(verts))), self.P(*inside))
        hs = [p[0] + p[1] for p in pts]
        zs = [p[2] for p in pts]
        uvs = [((h - min(hs)) / max(1e-6, max(hs) - min(hs)), (z - min(zs)) / max(1e-6, max(zs) - min(zs)))
               for h, z in zip(hs, zs)]
        return so._mesh(verts, [f], [[uvs[i] for i in f]], m, "poly")

    def cyl(self, a, b, z0, r, h, m, sides=10, r2=None):
        x, y, _ = self.P(a, b)
        return so.cylinder(x, y, z0, r, h, m, sides=sides, r2=r2)

    def sphere(self, a, b, z, r, m, seg=8, rings=5, squash=1.0):
        x, y, _ = self.P(a, b)
        return so.sphere(x, y, z, r, m, segments=seg, rings=rings, squash_z=squash)

    def geom_box(self, a0, b0, z0, a1, b1, z1):
        x0, y0, _ = self.P(a0, b0)
        x1, y1, _ = self.P(a1, b1)
        return ("box", min(x0, x1), min(y0, y1), z0, max(x0, x1), max(y0, y1), z1)


# --- the shed --------------------------------------------------------------------------------------
SA0, SA1 = 0.14, 1.86               # the back and front (door) walls
SB0, SB1 = 0.12, 2.88               # the end walls
SZ0 = 0.07                          # the cladding's foot, on the base
SZF, SZB = 2.02, 1.74               # the walls' tops, front (high) and back
ROOF_A = (0.06, 1.96)               # the roof's edges across (overhangs)
ROOF_B = (0.03, 2.97)
ROOF_T = 0.05
DOOR_B, DOOR_W, DOOR_H = 2.14, 0.72, 1.76
WIN_B, WIN_W, WIN_Z, WIN_H = 0.94, 0.62, 1.12, 0.50


def shed_roof_z(a):
    return SZB + (SZF - SZB) * (a - SA0) / (SA1 - SA0)


def garden_shed(run, away=False):
    """The shed whole, its door on the front (a's high side: east for NS, south for EW;
    `away`: mirrored, the door west for NS, north for EW, the plain back wall seen)."""
    F = Frame(run, flip_a=away)
    across, along = F.axes()
    sill_b = (WIN_B - (WIN_W + 0.14) / 2, WIN_B + (WIN_W + 0.14) / 2)
    drip = (along, sill_b[0], sill_b[1], F.P(SA1, 0)[0 if across == "x" else 1], WIN_Z - 0.07)
    clad = mat("sh_clad", pattern=p_shiplap(STAIN, drip=drip))
    trim = mat("sh_trim", pattern=p_wood(STAIN_TRIM, damp=True))
    felt = mat("sh_felt", pattern=p_felt(FELT_GREEN, across, (1.06,)))
    pad = [F.P(a, b) for a, b in ((0.08, 0.06), (1.92, 2.94))]
    rect = (min(p[0] for p in pad), min(p[1] for p in pad), max(p[0] for p in pad), max(p[1] for p in pad))
    base = mat("sh_base", pattern=p_pad(CONCRETE, rect, along))
    black = mat("sh_iron", (34, 34, 34), grime=0.04)
    galv = mat("sh_galv", (150, 152, 150), grime=0.04)
    brass = mat("sh_brass", (176, 140, 62), grime=0.05)
    door = mat("sh_door", pattern=p_vboards(STAIN, 6))
    wglass = mat("sh_wglass", pattern=p_window_glass())
    dark = mat("sh_dark", (40, 32, 26), grime=0.0)

    # The base: a concrete pad, a little bigger than the shed.
    F.box(1.0, 1.5, 0.0, 1.84, 2.88, SZ0, base)
    F.box(1.0, 1.5, SZ0, SA1 - SA0 - 0.02, SB1 - SB0 - 0.02, 0.03, dark)    # the bearers' shadow line
    # The walls: shiplap, the ends up to the roof's slope.
    zc = SZ0 + 0.02
    F.quad((SA1, SB0, zc), (0, SB1 - SB0, 0), (0, 0, SZF - zc), clad, (1, 0, 0))
    F.quad((SA0, SB0, zc), (0, SB1 - SB0, 0), (0, 0, SZB - zc), clad, (-1, 0, 0))
    for b, d in ((SB0, -1), (SB1, 1)):
        F.poly([(SA0, b, zc), (SA1, b, zc), (SA1, b, SZF), (SA0, b, SZB)], clad, (1.0, b - d, 1.0))
    # Corner trims.
    for a in (SA0, SA1):
        for b in (SB0, SB1):
            top = SZF if a == SA1 else SZB
            F.box(a, b, zc, 0.075, 0.075, top - zc, trim)
    # The roof: a felted deck on the slope, fascia and barge boards, a batten down each edge
    # (battens across the field as well read as a box's lid).
    a0, a1 = ROOF_A
    z0, z1 = shed_roof_z(a0), shed_roof_z(a1)
    F.slab((a0, ROOF_B[0], z0), (a1 - a0, 0, z1 - z0), (0, ROOF_B[1] - ROOF_B[0], 0), (0, 0, ROOF_T), felt)
    for a, z in ((a1, z1), (a0 - 0.025, z0)):                               # fascias, front and back
        F.slab((a, ROOF_B[0], z - 0.09), (0.025, 0, 0), (0, ROOF_B[1] - ROOF_B[0], 0), (0, 0, 0.15), trim)
    for b in (ROOF_B[0] - 0.025, ROOF_B[1]):                                # barge boards
        F.slab((a0 - 0.025, b, z0 - 0.09), (a1 - a0 + 0.05, 0, z1 - z0), (0, 0.025, 0), (0, 0, 0.15), trim)
    for b in (0.04, 2.96):                                                  # the edge battens
        F.slab((a0, b - 0.02, z0 + ROOF_T), (a1 - a0, 0, z1 - z0), (0, 0.04, 0), (0, 0, 0.025), trim)
    # The door: vertical boards, a frame, black T-hinges on its north (west) side, hasp and padlock.
    db0, db1 = DOOR_B - DOOR_W / 2, DOOR_B + DOOR_W / 2
    dz0, dz1 = SZ0 + 0.05, SZ0 + 0.05 + DOOR_H
    out = SA1 + 0.022
    F.slab((SA1, db0, dz0), (0.02, 0, 0), (0, DOOR_W, 0), (0, 0, DOOR_H), trim)        # the leaf's edge
    F.quad((out, db0, dz0), (0, DOOR_W, 0), (0, 0, DOOR_H), door, (1, 0, 0))
    for b in (db0 - 0.03, db1 + 0.03):                                                # the frame's jambs
        F.box(SA1 + 0.015, b, zc, 0.03, 0.06, dz1 - zc + 0.04, trim)
    F.box(SA1 + 0.015, DOOR_B, dz1, 0.03, DOOR_W + 0.12, 0.06, trim)                 # its head
    for z in (dz0 + 0.24, dz1 - 0.30):
        F.slab((out, db0 - 0.04, z), (0.008, 0, 0), (0, 0.46, 0), (0, 0, 0.035), black)   # the T-hinge's strap
        F.slab((out - 0.004, db0 - 0.07, z - 0.05), (0.008, 0, 0), (0, 0.05, 0), (0, 0, 0.135), black)  # its plate
    hz = SZ0 + 0.05 + 1.02
    F.slab((out, db1 - 0.16, hz), (0.008, 0, 0), (0, 0.16, 0), (0, 0, 0.04), galv)     # the hasp
    F.slab((out - 0.004, db1 + 0.01, hz - 0.01), (0.012, 0, 0), (0, 0.04, 0), (0, 0, 0.06), galv)   # the staple
    F.slab((out + 0.006, db1 - 0.01, hz - 0.075), (0.02, 0, 0), (0, 0.05, 0), (0, 0, 0.06), brass)   # the padlock
    F.slab((out + 0.010, db1 + 0.005, hz - 0.02), (0.008, 0, 0), (0, 0.02, 0), (0, 0, 0.03), galv)   # its shackle
    F.slab((out, db1 - 0.10, hz - 0.22), (0.012, 0, 0), (0, 0.03, 0), (0, 0, 0.08), black)  # a turn button below
    # The window: fixed, four panes, a stained frame and a sill.
    wb0 = WIN_B - WIN_W / 2
    F.quad((SA1 + 0.012, wb0, WIN_Z), (0, WIN_W, 0), (0, 0, WIN_H), wglass, (1, 0, 0))
    for b in (wb0 - 0.02, WIN_B + WIN_W / 2 + 0.02):                       # the frame: sides
        F.box(SA1 + 0.02, b, WIN_Z - 0.02, 0.04, 0.05, WIN_H + 0.04, trim)
    for z in (WIN_Z - 0.03, WIN_Z + WIN_H - 0.01):                         # top and bottom
        F.box(SA1 + 0.02, WIN_B, z, 0.04, WIN_W + 0.09, 0.045, trim)
    F.box(SA1 + 0.022, WIN_B, WIN_Z, 0.03, 0.03, WIN_H, trim)              # the glazing bars
    F.box(SA1 + 0.022, WIN_B, WIN_Z + WIN_H / 2 - 0.015, 0.03, WIN_W, 0.03, trim)
    F.box(SA1 + 0.04, WIN_B, WIN_Z - 0.07, 0.07, WIN_W + 0.14, 0.04, trim)  # the sill
    bake_wxy()
    return {"geometry": [F.geom_box(0.06, 0.04, 0.0, 1.94, 2.96, 2.12)]}


# --- the greenhouse --------------------------------------------------------------------------------
GA0, GA1 = 0.08, 1.92               # the side walls
GB0, GB1 = 0.08, 2.92               # the ends (GB1: the door's)
G_EAVE, G_RIDGE = 1.50, 2.20
G_FOOT = 0.13                       # the glass's foot, on the base channel
G_BAYS = 5
G_DOOR = (0.68, 1.32, 1.74)         # the door opening: across, and its height
VENT_BAY, VENT_LEN, VENT_OPEN = 2, 0.60, 20.0
DOOR_SLIDE = 0.24


def gh_roof_z(a):
    return G_EAVE + (G_RIDGE - G_EAVE) * max(0.0, 1 - abs(a - 1.0) / (1.0 - GA0))


def greenhouse(run, away=False):
    """The greenhouse whole, its sliding door on the end at b's high side (south for NS, east
    for EW; `away`: mirrored, the door north for NS, west for EW, the plain gable seen)."""
    F = Frame(run, flip_b=away)
    alu = mat("gh_alu", pattern=p_alu(ALU))
    alu_d = mat("gh_alu_dark", pattern=p_alu(ALU_DARK))
    gl = glass("gh_glass", F.ns)
    gl_leaf = glass("gh_glass_leaf", F.ns, cap=0.25)                     # the open leaf, over a fixed pane
    gl_roof = glass("gh_glass_roof", F.ns, roof=True)
    ring = [F.P(a, b) for a, b in ((GA0 - 0.05, GB0 - 0.05), (GA1 + 0.05, GB1 + 0.05))]
    rect = (min(p[0] for p in ring), min(p[1] for p in ring), max(p[0] for p in ring), max(p[1] for p in ring))
    kerb = mat("gh_kerb", pattern=p_pad(CONCRETE, rect, F.axes()[1], size=0.6))
    gravel = mat("gh_gravel", pattern=p_gravel(GRAVEL))
    path = mat("gh_path", pattern=p_slabs((150, 146, 136), "y" if F.ns else "x", size=0.6))
    bays = [GB0 + k * (GB1 - GB0) / G_BAYS for k in range(G_BAYS + 1)]
    bar = 0.028

    # The base: concrete edging slabs round the foot, the aluminium base channel on them.
    for a, b, sa, sb in ((1.0, GB0, GA1 - GA0 + 0.10, 0.10), (1.0, GB1, GA1 - GA0 + 0.10, 0.10),
                         (GA0, 1.5, 0.10, GB1 - GB0 - 0.10), (GA1, 1.5, 0.10, GB1 - GB0 - 0.10)):
        F.box(a, b, 0.0, sa, sb, 0.06, kerb)
    for a, b, sa, sb in ((1.0, GB0, GA1 - GA0, 0.04), (1.0, GB1, GA1 - GA0, 0.04),
                         (GA0, 1.5, 0.04, GB1 - GB0), (GA1, 1.5, 0.04, GB1 - GB0)):
        F.box(a, b, 0.06, sa, sb, G_FOOT - 0.06, alu)
    # The floor inside: gravel, a slab path down the middle.
    F.quad((GA0 + 0.05, GB0 + 0.05, 0.004), (GA1 - GA0 - 0.10, 0, 0), (0, GB1 - GB0 - 0.10, 0), gravel, (0, 0, 1))
    F.quad((0.72, GB0 + 0.05, 0.010), (0.56, 0, 0), (0, GB1 - GB0 - 0.10, 0), path, (0, 0, 1))
    # The glass: side walls, the roof's slopes (the vent's bay open under the vent), the ends.
    for a, d in ((GA1, 1), (GA0, -1)):
        F.quad((a, GB0, G_FOOT), (0, GB1 - GB0, 0), (0, 0, G_EAVE - G_FOOT), gl, (d, 0, 0))
    slope = math.hypot(1.0 - GA0, G_RIDGE - G_EAVE)
    vent_from = 1 - VENT_LEN / slope                                      # of the slope, eave to ridge
    for a, d in ((GA1, 1), (GA0, -1)):
        for k in range(G_BAYS):
            b0, b1 = bays[k], bays[k + 1]
            frac = vent_from if (d == 1 and k == VENT_BAY) else 1.0
            F.quad((a, b0, G_EAVE), (0, b1 - b0, 0), ((1.0 - a) * frac, 0, (G_RIDGE - G_EAVE) * frac), gl_roof,
                   (d * (G_RIDGE - G_EAVE), 0, 1.0 - GA0))
    ends_a = [GA0, 0.55, 1.0, 1.45, GA1]
    north = [(GA0, GB0, G_FOOT), (GA1, GB0, G_FOOT), (GA1, GB0, G_EAVE), (1.0, GB0, G_RIDGE), (GA0, GB0, G_EAVE)]
    F.poly(north, gl, (1.0, 1.5, 1.0))
    da0, da1, dh = G_DOOR
    for lo, hi in ((GA0, da0), (da1, GA1)):                               # the door end: either side of the door
        pts = [(lo, GB1, G_FOOT), (hi, GB1, G_FOOT), (hi, GB1, gh_roof_z(hi)), (lo, GB1, gh_roof_z(lo))]
        if lo < 1.0 < hi:
            pts.insert(3, (1.0, GB1, G_RIDGE))
        F.poly(pts, gl, (1.0, 1.5, 1.0))
    F.poly([(da0, GB1, dh), (da1, GB1, dh), (da1, GB1, gh_roof_z(da1)), (1.0, GB1, G_RIDGE), (da0, GB1, gh_roof_z(da0))],
           gl, (1.0, 1.5, 1.0))
    # The frame: corner posts, glazing bars, the mid rail, eaves and gutters, the ridge, roof bars.
    for a in (GA0, GA1):
        for b in (GB0, GB1):
            F.box(a, b, G_FOOT, 0.045, 0.045, G_EAVE - G_FOOT, alu)
    for b in bays[1:-1]:
        for a in (GA0, GA1):
            F.box(a, b, G_FOOT, bar + 0.01, bar, G_EAVE - G_FOOT, alu)
    for a in (GA0, GA1):
        F.box(a, 1.5, 0.80, bar + 0.012, GB1 - GB0, 0.03, alu)            # the mid rail
        F.box(a, 1.5, G_EAVE - 0.035, 0.05, GB1 - GB0 + 0.04, 0.05, alu)  # the eave beam
        F.box(a + (0.05 if a > 1 else -0.05), 1.5, G_EAVE - 0.06, 0.06, GB1 - GB0 + 0.06, 0.05, alu_d)   # the gutter
    F.box(1.0, 1.5, G_RIDGE - 0.02, 0.06, GB1 - GB0 + 0.04, 0.05, alu)    # the ridge bar
    for b in bays:
        for a in (GA0, GA1):
            F.slab((a, b - bar / 2, G_EAVE + 0.005), (1.0 - a, 0, G_RIDGE - G_EAVE), (0, bar, 0), (0, 0, 0.03), alu)
    for b, ends in ((GB0, ends_a), (GB1, [GA0, 0.40, da0, da1, 1.60, GA1])):
        for a in ends[1:-1]:
            F.box(a, b, G_FOOT, bar, bar + 0.01, gh_roof_z(a) - G_FOOT, alu)
        for a0_, a1_ in zip(ends, ends[1:]):                              # the mid rail on the ends
            if b == GB1 and a0_ == da0:
                continue
            F.box(0.5 * (a0_ + a1_), b, 0.80, a1_ - a0_, bar + 0.012, 0.03, alu)
        F.box(1.0, b, G_EAVE - 0.035, GA1 - GA0, 0.045, 0.05, alu)       # the end's eave rail
        for a0_, a1_ in ((GA0, 1.0), (1.0, GA1)):                         # the gable's rafters
            F.slab((a0_, b - 0.022, gh_roof_z(a0_) - 0.03), (a1_ - a0_, 0, gh_roof_z(a1_) - gh_roof_z(a0_)),
                   (0, 0.045, 0), (0, 0, 0.05), alu)
    F.box(1.0, GB1, dh, da1 - da0 + 0.04, bar + 0.012, 0.035, alu)       # over the doorway
    # The roof vent: a framed light hinged at the ridge, propped open.
    vb0, vb1 = bays[VENT_BAY] + 0.025, bays[VENT_BAY + 1] - 0.025
    th = math.atan2(G_RIDGE - G_EAVE, 1.0 - GA0) - math.radians(VENT_OPEN)
    du, dz = math.cos(th) * VENT_LEN, -math.sin(th) * VENT_LEN
    top = (1.0 + 0.02, vb0, G_RIDGE + 0.02)
    F.quad(top, (du, 0, dz), (0, vb1 - vb0, 0), gl_roof, (-dz, 0, du))
    for b in (vb0, vb1 - 0.03):
        F.slab((top[0], b, top[2]), (du, 0, dz), (0, 0.03, 0), (0, 0, 0.03), alu)
    F.slab((top[0] + du - 0.01, vb0, top[2] + dz - 0.01), (0.03, 0, 0), (0, vb1 - vb0, 0), (0, 0, 0.035), alu)
    lo_a = GA1 - (GA1 - 1.0) * vent_from                                  # where the roof glass stops
    lo_z = G_EAVE + (G_RIDGE - G_EAVE) * vent_from
    F.slab((lo_a, vb0, lo_z), (0.0, vb1 - vb0, 0), (0.03, 0, 0), (0, 0, 0.03), alu)   # the opening's cill bar
    mid_b = 0.5 * (vb0 + vb1)
    F.slab((lo_a - 0.02, mid_b - 0.01, lo_z + 0.03), (top[0] + du - lo_a + 0.01, 0, top[2] + dz - lo_z - 0.03),
           (0, 0.02, 0), (0, 0, 0.015), alu_d)                            # the stay
    # The sliding door: a framed glass leaf outside the end wall on a track over it, slid
    # DOOR_SLIDE aside (a summer's day: the doorway open a little for the air).
    dbo = GB1 + 0.035
    l0, l1 = da0 - 0.02 - DOOR_SLIDE, da1 + 0.02 - DOOR_SLIDE              # the leaf
    t0, t1 = l0 - 0.02, da1 + 0.06                                         # the track: no longer than the
    F.box(0.5 * (t0 + t1), dbo, dh + 0.04, t1 - t0, 0.03, 0.045, alu)     # leaf's run (it stuck out of the gable)
    F.quad((l0, dbo, G_FOOT - 0.02), (l1 - l0, 0, 0), (0, 0, dh - G_FOOT + 0.06), gl_leaf, (0, 1, 0))
    for a in (l0, l1):
        F.box(a, dbo, G_FOOT - 0.04, 0.04, 0.035, dh - G_FOOT + 0.10, alu)
    for z in (G_FOOT - 0.04, 0.80, dh + 0.01):
        F.box(0.5 * (l0 + l1), dbo, z, l1 - l0 + 0.04, 0.035, 0.035, alu)
    F.box(l1 - 0.04, dbo + 0.025, 0.85, 0.02, 0.02, 0.22, alu_d)          # the handle
    F.box(da1, GB1, G_FOOT, 0.035, 0.04, dh - G_FOOT, alu)                # the doorway's jamb, seen now
    F.box(0.5 * (l1 + da1), GB1, 0.06, da1 - l1, 0.05, G_FOOT - 0.06, alu_d)   # its threshold
    # Inside: grow-bags with tomatoes along both sides, slatted staging with pots, a watering can.
    rng = np.random.default_rng(7)
    leaf_mats = [mat(f"gh_leaf{i}", pattern=p_leaf(tuple(int(v * f) for v in LEAF))) for i, f in
                 enumerate((0.80, 1.0, 1.15))]
    red = mat("gh_tomato", TOMATO_RED, grime=0.05)
    orange = mat("gh_tomato_o", (214, 120, 40), grime=0.05)
    green_t = mat("gh_tomato_g", (122, 160, 64), grime=0.05)
    cane = mat("gh_cane", CANE, grime=0.06)
    stem = mat("gh_stem", (70, 104, 52), grime=0.0)
    compost = mat("gh_compost", COMPOST, grime=0.10)
    bags = [(a_c, b0, b1) for a_c, spans in ((1.60, ((0.34, 1.38), (1.52, 2.56))), (0.40, ((1.52, 2.56),)))
            for b0, b1 in spans]
    plants = [(a_c, b0 + (b1 - b0) * (j + 0.5) / 3) for a_c, b0, b1 in bags for j in range(3)]
    bag = mat("gh_bag", pattern=p_growbag([F.P(a, b)[:2] for a, b in plants]))
    for a_c, b0, b1 in bags:
        grow_bag(F, a_c, b0, b1, bag)
    for a_c, b in plants:
        tomato_plant(F, a_c, b, rng, leaf_mats, (red, orange, green_t), cane, stem)
    # The staging at the back of the far side: aluminium legs, timber slats, pots.
    slat = mat("gh_slat", pattern=p_wood((168, 128, 84)))
    st_a0, st_a1, st_b0, st_b1, st_z = 0.16, 0.66, 0.22, 1.36, 0.74
    for a in (st_a0 + 0.02, st_a1 - 0.02):
        for b in (st_b0 + 0.02, st_b1 - 0.02):
            F.box(a, b, 0.0, 0.025, 0.025, st_z, alu)
        F.box(a, 0.5 * (st_b0 + st_b1), 0.20, 0.025, st_b1 - st_b0, 0.025, alu)
    for k in range(5):
        a = st_a0 + 0.05 + k * (st_a1 - st_a0 - 0.10) / 4
        F.box(a, 0.5 * (st_b0 + st_b1), st_z, 0.075, st_b1 - st_b0, 0.022, slat)
    terra = mat("gh_pot", TERRACOTTA, grime=0.10)
    blackpot = mat("gh_pot_black", (36, 36, 36), grime=0.04)
    seedling = leaf_mats[2]
    for a, b, r, m in ((0.30, 0.38, 0.075, terra), (0.50, 0.46, 0.065, blackpot), (0.32, 0.66, 0.06, terra),
                       (0.52, 0.80, 0.075, terra), (0.30, 0.98, 0.065, blackpot), (0.50, 1.16, 0.07, terra)):
        z = st_z + 0.022
        F.cyl(a, b, z, r * 0.75, r * 1.3, m, sides=10, r2=r)
        F.cyl(a, b, z + r * 1.3 - 0.01, r * 0.92, 0.012, compost, sides=10)
        for _ in range(2):
            F.sphere(a + rng.uniform(-0.02, 0.02), b + rng.uniform(-0.02, 0.02), z + r * 1.3 + rng.uniform(0.03, 0.08),
                     r * rng.uniform(0.6, 0.9), seedling, seg=6, rings=4, squash=0.8)
    for a, b, r in ((0.30, 0.50, 0.09), (0.52, 0.70, 0.08)):                # spare pots stacked under it
        F.cyl(a, b, 0.0, r * 0.75, r * 1.5, terra, sides=10, r2=r)
    # A green plastic watering can just inside the door, behind the open leaf's glass, its
    # spout and pale rose seen through the open doorway (behind two layers of glass, or a
    # bar, they were lost); the handle a hoop.
    can = mat("gh_can", CAN_GREEN, grime=0.08)
    rose = mat("gh_can_rose", (196, 190, 168), grime=0.05)
    ca, cb = 0.54, 2.68
    F.cyl(ca, cb, 0.01, 0.10, 0.24, can, sides=10)
    F.cyl(ca, cb, 0.25, 0.05, 0.015, can, sides=8)                                # the filler's rim
    F.slab((ca + 0.05, cb - 0.05, 0.07), (0.17, -0.17, 0.24), (0.028, 0.028, 0), (0, 0, 0.04), can)   # the spout,
    # turned so it runs across the view, out into the doorway
    F.sphere(ca + 0.235, cb - 0.235, 0.325, 0.045, rose, seg=8, rings=5, squash=1.0)    # the rose
    for a in (ca - 0.09, ca + 0.09):
        F.box(a, cb, 0.24, 0.02, 0.025, 0.08, can)
    F.box(ca, cb, 0.31, 0.20, 0.025, 0.025, can)
    bake_wxy()
    return {"geometry": [F.geom_box(GA0 - 0.04, GB0 - 0.04, 0.0, GA1 + 0.05, GB1 + 0.06, G_RIDGE)]}


def grow_bag(F, a_c, b0, b1, m, w=0.38, h=0.11, z0=0.01, na=10, nb=24):
    """A grow-bag lying along b: a pillow (its top domed across and rounded off at its ends),
    a heightfield over the floor whose edges curl down to it."""
    def ease(n):                                                            # 0..1, closer at the ends
        return [0.5 - 0.5 * math.cos(math.pi * i / n) for i in range(n + 1)]
    ta, tb = ease(na), ease(nb)
    verts, idx = [], {}
    for i, u in enumerate(ta):
        for j, v in enumerate(tb):
            ga = max(0.0, 1 - abs(2 * u - 1) ** 4) ** 0.35
            gb = max(0.0, 1 - abs(2 * v - 1) ** 10) ** 0.35
            idx[i, j] = len(verts)
            verts.append(F.P(a_c - w / 2 + w * u, b0 + (b1 - b0) * v, z0 + h * ga * gb))
    inside = F.P(a_c, 0.5 * (b0 + b1), z0 - 0.05)
    faces = [so._outward(verts, [idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]], inside)
             for i in range(na) for j in range(nb)]
    so._mesh(verts, faces, [[(0, 0)] * 4 for _ in faces], m, "bag")


def tomato_plant(F, a, b, rng, leaf_mats, fruit_mats, cane, stem):
    """A cordon tomato in a grow-bag: a cane, its stem tied in, dense clusters of flat,
    drooping leaves up it (each a squashed, stretched, tilted ellipsoid), trusses of fruit."""
    h = rng.uniform(1.25, 1.45)
    side = -0.05 if a > 1 else 0.05                                         # the cane on the path's side
    F.cyl(a + side, b, 0.10, 0.007, h + 0.12, cane, sides=5)
    F.cyl(a, b, 0.10, 0.012, h - 0.05, stem, sides=5)
    n = 11
    for k in range(n):                                                      # leaves: dense, flat, irregular
        z = 0.20 + (h - 0.20) * k / (n - 1) + rng.uniform(-0.04, 0.04)
        r = 0.10 - 0.04 * k / (n - 1)
        for _ in range(5):
            o = F.sphere(a + rng.uniform(-0.12, 0.12), b + rng.uniform(-0.14, 0.14), z + rng.uniform(-0.04, 0.03),
                         r * rng.uniform(0.55, 1.05), leaf_mats[rng.integers(len(leaf_mats))], seg=6, rings=4,
                         squash=rng.uniform(0.30, 0.45))
            o.scale.x *= rng.uniform(0.7, 1.5)
            o.scale.y *= rng.uniform(0.7, 1.5)
            o.rotation_euler = (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0, math.pi))
    for t in range(3):                                                      # trusses: ripe low, green higher
        z = 0.34 + t * 0.24
        da = 0.10 if a > 1 else -0.10                                       # on the side towards the glass
        m = fruit_mats[0] if t == 0 else fruit_mats[1] if t == 1 and rng.random() < 0.6 else fruit_mats[2]
        for j in range(4):
            F.sphere(a + da + rng.uniform(-0.03, 0.03), b + rng.uniform(-0.06, 0.06), z + rng.uniform(-0.05, 0.03),
                     rng.uniform(0.026, 0.034), m, seg=7, rings=5)


slot = so.slot
g2 = [slot(f"garden_shed_NS_{gx}{gy}", garden_shed, ("NS",), None, (gx, gy)) for gx, gy in NS_GRID]
g2 += [slot(f"garden_shed_EW_{gx}{gy}", garden_shed, ("EW",), None, (gx, gy)) for gx, gy in EW_GRID]
g2 += [slot(f"greenhouse_NS_{gx}{gy}", greenhouse, ("NS",), None, (gx, gy)) for gx, gy in NS_GRID]
g2 += [slot(f"greenhouse_EW_{gx}{gy}", greenhouse, ("EW",), None, (gx, gy)) for gx, gy in EW_GRID]
# The door-away versions (mirrored: the door on the side the camera does not see).
g2 += [slot(f"garden_shed_NS_doorW_{gx}{gy}", garden_shed, ("NS", True), None, (gx, gy)) for gx, gy in NS_GRID]
g2 += [slot(f"garden_shed_EW_doorN_{gx}{gy}", garden_shed, ("EW", True), None, (gx, gy)) for gx, gy in EW_GRID]
g2 += [slot(f"greenhouse_NS_doorN_{gx}{gy}", greenhouse, ("NS", True), None, (gx, gy)) for gx, gy in NS_GRID]
g2 += [slot(f"greenhouse_EW_doorW_{gx}{gy}", greenhouse, ("EW", True), None, (gx, gy)) for gx, gy in EW_GRID]
so.SHEETS[SHEET] = g2 + [slot("empty")] * (-len(g2) % 8)

if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    so.piece = piece_overlap
    so.render_sheet(SHEET, set(args))
