"""An enterable English aluminium greenhouse, as a tiny BuildingEd building: walls_greenhouse_uk_01.

    python greenhouse_kit.py            (KnoxMap's Python)

Writes Tile_creator/build/sheets/<group>/walls_greenhouse_uk_01.png (+ .slots.json, each slot's
vanilla piece, which pack.py's _add_slots gives the slot's properties and depth picture) and
previews in asset_creator/build/preview/greenhouse_kit*.png: a 3 x 4 greenhouse built from the
pieces on grass (glazed, door shut; dwarf-walled, door open; and both without the roof, seen
inside), and each piece alone.

The building: one room named "greenhouse" (B42 farming treats crops in such a room as under
cover), walls of these pieces, the door's frame and leaf, and the flat glass roof laid as a floor
on the level above - the construction of vanilla's own Muldraugh greenhouses (walls_commercial_01
glass walls, roofs_02_55 on the level above), with our own art. The look is our closed garden
greenhouse's (asset_creator/src/garden_structures.py, garden_uk_02): a plain mill-finish
aluminium 6' x 8' house of about 1990 - dull aluminium (ALU, bars shaded to ~123), green-grey
horticultural glass mostly see-through (alpha ~100-165, a soft sheen on the panes that catch the
sky, a faint algae line at each pane's foot).

Slots (8 columns, 2 rows):

    slot  piece                                         likes (properties, depth)
    0     West wall, glazed                             walls_exterior_house_01_32
    1     North wall, glazed                            walls_exterior_house_01_33
    2     NorthWest corner, glazed (heavy corner post)  walls_exterior_house_01_34
    3     SouthEast post (aluminium)                    walls_exterior_house_01_35
    4     West door frame, glazed                       walls_exterior_house_01_42
    5     North door frame, glazed                      walls_exterior_house_01_43
    6     West wall, brick dwarf wall under glazing     walls_exterior_house_01_32
    7     North wall, brick dwarf wall under glazing    walls_exterior_house_01_33
    8     door, West, closed                            fixtures_doors_01_0
    9     door, North, closed                           fixtures_doors_01_1
    10    door, West, open                              fixtures_doors_01_2
    11    door, North, open                             fixtures_doors_01_3
    12    glass roof, bars along x                      roofs_02_55
    13    glass roof, bars along y                      roofs_02_55
    14    NorthWest corner, dwarf wall (brick and cill  walls_exterior_house_01_34
          turn the corner, the post stops on the cill)
    15    SouthEast post, dwarf wall (aluminium post    walls_exterior_house_01_35
          on a brick pier with a cill cap at 0.66 m)

Every wall piece has the outline of the vanilla piece it stands in for (its alpha, as wall_kit.py;
no vanilla pixel is copied), filled by projecting our glazing onto the wall faces (walls.py's
camera: x = 63 + 64 (wx - wy), y = 192 + 32 (wx + wy) - 64 z; a storey 192 px), west faces at
walls.EAST_LIGHT, tops at walls.TOP_LIGHT. The glazing, a storey high (64 px a metre):
- glazed: glass nearly to the ground, as English aluminium houses of about 1990, on a slim
  base channel (0.08 m), a mid rail at 1.0 m, the panes lapped (a faint double-glass line) at
  0.55, 1.6 and 2.2 m, an eaves rail at the top;
- dwarf wall: red brick to 0.6 m (the garden walls' photo brick, stretcher bond), a stone cill,
  the base channel, panes lapped at 1.3 and 1.9 m, the eaves rail;
- vertical glazing bars every 0.5 m (a piece is a metre, so 0.6 m bays could not repeat piece to
  piece; 0.5 m is the nearest that does).
The corner posts (slots 2, 3, 14, 15) are solid aluminium, 6 px; on the dwarf wall (14, 15) the
post stops on the cill and the brick and cill turn the corner below it (slot 15: a brick pier the
post's width, capped by the cill).
The door frames take the same glazing with an aluminium frame round vanilla's opening (2 px). The
doors are drawn from their geometry, as street_objects.py's front doors (the leaf fitted to
vanilla's door sprites' outlines: 0.74 m shut / 0.80 open x 2.38 x 0.045 m, hinged 0.12 m in): an
aluminium-framed glazed door, a slim bottom rail (0.08 m, as the walls' base channel), a mid rail
and a dark handle. The roof tiles are the floor square of the level above (roofs_02_55's
diamond), glass with glazing bars 0.5 m apart and faint laps across them.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wall_kit as WK  # noqa: E402  (its path set-up brings Tile_creator/src in)
import flags  # noqa: E402
import floor_tiles as F  # noqa: E402
import walls as W  # noqa: E402
from sheet_paths import sheet_file  # noqa: E402

SHEET = "walls_greenhouse_uk_01"
AC = os.path.dirname(os.path.dirname(HERE))
PREVIEW = os.path.join(AC, "build", "preview")
STOREY = 192
PX = 64

# The garden greenhouse's colours (garden_structures.py).
ALU = np.array((160, 164, 165), float)            # plain mill-finish aluminium, dulled
ALU_SHADE = np.array((122, 125, 126), float)      # a bar's shaded side
ALU_LIT = np.array((172, 176, 177), float)        # a rail's top edge catching the light
ALU_DARK = np.array((128, 132, 133), float)       # the handle, the frame's reveal
GLASS_TINT = np.array((150, 172, 164), float)     # horticultural glass: green-grey
GLASS_SHEEN = np.array((206, 216, 214), float)
ALGAE = np.array((104, 120, 92), float)           # the green line at a pane's foot
STONE = np.array((190, 184, 168), float)          # the dwarf wall's cill
GLASS_A, SHEEN_A = 100, 65                        # glass alpha: clear, and the most a sheen adds

SLOTS = [
    ("west", "walls_exterior_house_01_32"), ("north", "walls_exterior_house_01_33"),
    ("corner", "walls_exterior_house_01_34"), ("post", "walls_exterior_house_01_35"),
    ("door_frame_west", "walls_exterior_house_01_42"), ("door_frame_north", "walls_exterior_house_01_43"),
    ("dwarf_west", "walls_exterior_house_01_32"), ("dwarf_north", "walls_exterior_house_01_33"),
    ("door_closed_W", "fixtures_doors_01_0"), ("door_closed_N", "fixtures_doors_01_1"),
    ("door_open_W", "fixtures_doors_01_2"), ("door_open_N", "fixtures_doors_01_3"),
    ("roof_x", "roofs_02_55"), ("roof_y", "roofs_02_55"),
    ("dwarf_corner", "walls_exterior_house_01_34"), ("dwarf_post", "walls_exterior_house_01_35"),
]
# The glazed walls are seen through, as vanilla's fences and its glass corner are (WallWTrans, WallNTrans,
# WallNWTrans: still walls, not hopped over), glass to the game; not vanilla's brick's plain wall flags.
# (Vanilla's shop glass is a window wall instead, whose smashed and glass-removed pictures are other
# sprites of its sheet: none here.)
SEE_THROUGH = {"west": "WallWTrans", "north": "WallNTrans", "corner": "WallNWTrans",
               "dwarf_west": "WallWTrans", "dwarf_north": "WallNTrans", "dwarf_corner": "WallNWTrans"}
PLAIN = {"west": "WallW", "north": "WallN", "corner": "WallNW", "dwarf_west": "WallW", "dwarf_north": "WallN",
         "dwarf_corner": "WallNW"}


def slot_entry(name, like):
    """The slots.json entry: the vanilla piece, or for a glazed wall the piece with its flags swapped."""
    if name not in SEE_THROUGH:
        return like
    return {"like": like, "props": [[SEE_THROUGH[name], ""], ["MaterialType", "Glass"]],
            "drop": [PLAIN[name], "IsPaintable", "RoofWallStart"]}


def m_to_row(z: float) -> int:
    """A height in metres -> the texture row (0 at the storey's top)."""
    return int(round(STOREY - z * PX))


# ---- glass -------------------------------------------------------------------------------------
def glass_fill(rgba: np.ndarray, mask: np.ndarray, rng, slant=0.5, roof=False) -> None:
    """Fill `mask` of `rgba` (float, h x w x 4) with glass, pane by pane (a pane: a connected
    part of the mask). Some panes catch the sky: a soft slanting streak of sheen, paler and less
    see-through; a faint algae line at each pane's foot (not on the roof: its panes have no foot
    on screen)."""
    lab, n = ndimage.label(mask)
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        y0, y1, x0 = ys.min(), ys.max(), xs.min()
        catch = rng.uniform(0.45, 1.0) if rng.random() < (0.7 if roof else 0.55) else rng.uniform(0.05, 0.2)
        d = (xs - x0) + slant * (ys - y0)
        span = d.max() + 1
        c = rng.uniform(0.15, 0.85) * span
        wid = max(4.0, 0.22 * span)
        s = catch * (0.75 * np.exp(-((d - c) / wid) ** 2) + 0.18)
        s += 0.06 * (1 - ys / max(1, rgba.shape[0]))                # higher up, a little more sky
        s += rng.normal(0, 0.02, len(ys))                            # the glass's own unevenness
        s = np.clip(s, 0, 1)
        col = GLASS_TINT[None] * (1 - s[:, None]) + GLASS_SHEEN[None] * s[:, None]
        a = GLASS_A + SHEEN_A * s
        if not roof and y1 - y0 > 6:
            foot = ys >= y1 - 1
            col[foot] = col[foot] * 0.45 + ALGAE * 0.55
            a[foot] += 35
        rgba[ys, xs, :3] = col
        rgba[ys, xs, 3] = a


def _bar(rgba, rows=None, cols=None, horizontal=True):
    """An aluminium bar over `rows` x `cols`: lit on its first line, shaded on its last."""
    sub = rgba[rows, cols]
    sub[..., :3] = ALU
    sub[..., 3] = 255
    if horizontal:
        sub[0, :, :3] = ALU_LIT
        if sub.shape[0] > 1:
            sub[-1, :, :3] = ALU_SHADE
    else:
        if sub.shape[1] > 1:
            sub[:, -1, :3] = ALU_SHADE
    rgba[rows, cols] = sub


BAR_U = (0, 32)                       # the vertical glazing bars, 2 px, every 0.5 m
GLAZED_FOOT = 0.08                    # the glazed wall's base channel: glass from here up
CILL = 0.66                           # the dwarf wall's cill top (brick to 0.6 m, a 0.06 m stone cill)


def glazing(kind: str, rng) -> np.ndarray:
    """A face's glazing: a storey (192 rows, 0 at the top) by a metre (64 columns), RGBA float,
    before the face's light."""
    t = np.zeros((STOREY, PX, 4))
    if kind == "glazed":
        glass_lo, laps = m_to_row(GLAZED_FOOT), (m_to_row(0.55), m_to_row(1.6), m_to_row(2.2))
        mid = m_to_row(1.0)
    else:                                                            # dwarf wall
        glass_lo, laps, mid = m_to_row(CILL + 0.06), (m_to_row(1.3), m_to_row(1.9)), None
    eave = 6                                                         # the eaves rail: 0.09 m
    glass = np.zeros((STOREY, PX), bool)
    glass[eave:glass_lo] = True
    for u in BAR_U:
        glass[:, u:u + 2] = False
    if mid is not None:
        glass[mid:mid + 3] = False
    glass_fill(t, glass, rng)
    for y in laps:                                                   # two panes overlapping: double glass
        line = glass[y]
        t[y, line, :3] = t[y, line, :3] * 0.82 + GLASS_TINT * 0.10
        t[y, line, 3] = np.minimum(255, t[y, line, 3] + 45)
    for u in BAR_U:
        _bar(t, slice(eave, glass_lo), slice(u, u + 2), horizontal=False)
    _bar(t, slice(0, eave), slice(None))                             # the eaves rail
    t[eave - 2, :, :3] = ALU * 0.92                                  # the rail's lip
    if mid is not None:
        _bar(t, slice(mid, mid + 3), slice(None))
    if kind == "glazed":                                             # the base channel: a slim bottom rail
        lo = slice(glass_lo, STOREY)
        t[lo, :, :3] = ALU
        t[lo, :, 3] = 255
        t[glass_lo, :, :3] = ALU_LIT
        t[STOREY - 2, :, :3] = ALU_SHADE                             # its lower lip
        t[STOREY - 1, :, :3] = ALU_SHADE * np.array([0.84, 0.86, 0.84])   # splashed grime at the foot
    else:
        brick_lo = m_to_row(CILL - 0.06)
        cill = m_to_row(CILL)
        brick, mortar = WK._photo_bricks(rng, flags.LEVEL)
        bt = WK.bond_texture(brick, mortar * 0.95, rng, "stretcher")
        t[brick_lo:, :, :3] = bt[brick_lo:]
        t[STOREY - W.DAMP[0]:, :, :3] *= W.DAMP[1]
        t[cill:brick_lo, :, :3] = STONE                              # the cill, its top lit
        t[cill, :, :3] = STONE * 1.06
        t[brick_lo - 1, :, :3] = STONE * 0.72                        # its drip's shadow
        t[glass_lo:cill, :, :3] = ALU                                # the base channel
        t[glass_lo, :, :3] = ALU_LIT
        t[cill - 1, :, :3] = ALU_SHADE
        t[glass_lo:, :, 3] = 255
    return t


# ---- the wall pieces ----------------------------------------------------------------------------
def paint(mask: np.ndarray, textures: dict, post: bool = False, post_to: float | None = None) -> np.ndarray:
    """Fill a vanilla wall piece's outline with our glazing (`textures`: "W" and "N" faces).
    The corner's and the post's corner posts are solid aluminium, down to the ground or, given
    `post_to` (m), stopping there (on the dwarf wall's cill: below it the faces' brick and cill
    turn the corner); an opening (the door frame's) gets a 2 px aluminium frame, its inner line
    darker (the reveal)."""
    alpha = mask[..., 3] > 0
    out = np.zeros((256, 128, 4), float)
    xs = np.nonzero(alpha.any(0))[0]
    split = 999 if xs.max() <= 67 else (-1 if xs.min() >= 58 else 64)   # as wall_kit.paint
    if post:                                                         # a post shows both faces, as the corner's post
        split = 64
    corner = split == 64
    _ys, _xs = np.mgrid[0:256, 0:128]
    for side, cols in (("W", _xs < split), ("N", _xs >= split)):
        u, v, panel, _dep = WK.FACES[side]
        here = alpha & cols
        if not here.any():
            continue
        light = W.EAST_LIGHT if side == "W" else 1.0
        vi = np.clip(np.floor(v), 0, STOREY - 1).astype(int)        # (below the foot: the foot's row)
        tex = textures[side]
        col = tex[vi, u].copy()
        col[..., :3] *= light
        top = v < 0                                                  # the wall's top: the eaves rail's
        col[top, :3] = ALU * W.TOP_LIGHT
        col[top, 3] = 255
        hole = ndimage.binary_erosion(panel & cols, iterations=2) & ~alpha
        if hole.any() and not post:                                  # (a post's whole face is 'open')
            # the jambs beside the opening (vanilla's are 0.1 m): solid aluminium door posts, not
            # slivers of glass cut by the rails (review of the preview: they read as clutter)
            jamb = here & (v >= v[hole].min()) & ~top
            col[jamb, :3] = ALU * 0.96 * light
            col[jamb, 3] = 255
            rim = here & ndimage.binary_dilation(hole, iterations=2) & ~top
            reveal = here & ndimage.binary_dilation(hole, iterations=1) & ~top
            col[rim, :3] = ALU * light
            col[reveal, :3] = ALU_DARK * light
            col[rim, 3] = 255
        if post or corner:                                           # the corner post, 6 px
            cp = here & (_xs >= 60) & (_xs <= 65) & ~top
            if post_to is not None:
                cp &= v < m_to_row(post_to)
            col[cp, :3] = (ALU if side == "N" else ALU * W.EAST_LIGHT)
            col[cp & ((_xs == 60) | (_xs == 65)), :3] = ALU_SHADE * light
            col[cp, 3] = 255
        out[here] = col[here]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---- the door ---------------------------------------------------------------------------------
# The leaf: fitted to vanilla's door sprites' alpha (fixtures_doors_01_0-3, outline IoU 0.99 shut,
# 0.98 open): hinged 0.12 m in, 2.38 m high, 0.045 thick; vanilla draws the shut leaf 0.74 m wide
# and the open one 0.80 (street_objects.py's 0.8 x 2.35 leaf ran 2-3 px past the shut outline).
DOOR_HINGE, DOOR_H, DOOR_T = 0.12, 2.38, 0.045
DOOR_W = {"closed": 0.74, "open": 0.80}


def proj(p):
    return np.array([63 + PX * (p[0] - p[1]), 192 + PX / 2 * (p[0] + p[1]) - PX * p[2]])


def draw_face(out, origin, a, b, tex, light):
    """Composite the world face origin + s a + t b (s, t in 0..1) onto `out` (float RGBA),
    `tex` (rows along t, columns along s, float RGBA) at `light`, nearest, 'over'."""
    o, a, b = (np.array(v, float) for v in (origin, a, b))
    so, sa, sb = proj(o), proj(o + a) - proj(o), proj(o + b) - proj(o)
    m = np.linalg.inv(np.stack([sa, sb], 1))
    ys, xs = np.mgrid[0:256, 0:128] + 0.5
    s, t = np.einsum("ij,jyx->iyx", m, np.stack([xs - so[0], ys - so[1]]))
    inside = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
    h, w = tex.shape[:2]
    texel = tex[np.clip((t * h).astype(int), 0, h - 1), np.clip((s * w).astype(int), 0, w - 1)]
    src_a = texel[..., 3] / 255 * inside
    rgb = np.clip(texel[..., :3] * light, 0, 255)
    dst_a = out[..., 3] / 255
    oa = src_a + dst_a * (1 - src_a)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[..., :3] = np.where(oa[..., None] > 0,
                                (rgb * src_a[..., None] + out[..., :3] * (dst_a * (1 - src_a))[..., None]) / oa[..., None],
                                0)
    out[..., 3] = oa * 255


def door_texture(rng, width: float) -> np.ndarray:
    """The leaf's face, hinge side at column 0, top at row 0: 0.8 x 2.35 m at 64 px a metre.
    Stiles and top rail 3 px, a mid rail at 0.8 m, a slim bottom rail 0.08 m, glass between."""
    w, h = int(round(width * PX)), int(round(DOOR_H * PX))
    t = np.zeros((h, w, 4))
    glass = np.ones((h, w), bool)
    kick = h - int(round(GLAZED_FOOT * PX))                          # the bottom rail, as the walls' channel
    mid = h - int(round(0.80 * PX))
    glass[:3] = glass[kick:] = False
    glass[:, :3] = glass[:, w - 3:] = False
    glass[mid:mid + 4] = False
    glass_fill(t, glass, rng, slant=0.6)
    _bar(t, slice(0, 3), slice(None))
    _bar(t, slice(mid, mid + 4), slice(None))
    _bar(t, slice(None), slice(0, 3), horizontal=False)
    _bar(t, slice(None), slice(w - 3, w), horizontal=False)
    t[:, 0, :3] = ALU_LIT
    t[kick:, :, :3] = ALU * 0.93
    t[kick:, :, 3] = 255
    t[kick, :, :3] = ALU_LIT
    t[h - 2:, :, :3] *= 0.86
    hy = h - int(round(1.0 * PX))                                    # the handle: a dark pull, latch side
    t[hy - 7:hy + 7, w - 6:w - 4, :3] = ALU_DARK * 0.62
    t[hy - 7:hy + 7, w - 6:w - 4, 3] = 255
    t[hy - 7:hy + 7, w - 4, :3] = ALU_DARK * 0.85
    return t


def door(state: str, tex: dict) -> np.ndarray:
    """The leaf as vanilla's lie (street_objects.front_door): shut in the W or N edge, or open
    90 degrees into the square about its hinge. o: the hinge corner, a: along the leaf, t: its
    thickness. Drawn: its edge at the latch end, its top, then the face towards the camera."""
    hg = DOOR_HINGE
    o, a, t = {"closed_W": ((0.0015, hg), (0, 1), (1, 0)), "closed_N": ((hg, 0.0015), (1, 0), (0, 1)),
               "open_W": ((0.024, hg), (1, 0), (0, 1)), "open_N": ((hg, 0.024), (0, 1), (1, 0))}[state]
    dw = DOOR_W[state.split("_")[0]]
    o, a, t = np.array(o + (0,), float), np.array(a + (0,), float), np.array(t + (0,), float)
    up = np.array((0, 0, 1.0))
    light_of = lambda n: W.EAST_LIGHT if n[0] > 0 else 1.0
    out = np.zeros((256, 128, 4))
    edge = np.zeros((4, 4, 4))
    edge[..., :3], edge[..., 3] = ALU * 0.96, 255
    top = edge.copy()
    top[..., :3] = ALU * W.TOP_LIGHT
    draw_face(out, o + a * dw + up * DOOR_H, t * DOOR_T, -up * DOOR_H, edge, light_of(a))
    draw_face(out, o + up * DOOR_H, a * dw, t * DOOR_T, top, 1.0)
    draw_face(out, o + t * DOOR_T + up * DOOR_H, a * dw, -up * DOOR_H, tex[state.split("_")[0]], light_of(t))
    return np.clip(out, 0, 255).astype(np.uint8)


# ---- the roof ---------------------------------------------------------------------------------
def roof(mask: np.ndarray, along: str, rng) -> np.ndarray:
    """The flat glass roof: the floor square of the level above (roofs_02_55's outline),
    glass with glazing bars 3 px wide (0.05 m, lit from above, shaded on one side) every 0.5 m
    running along x (`along` "x") or y, faint laps across them every 0.5 m."""
    tex = np.zeros((PX, PX, 4))                                      # rows: across the bars, cols: along
    glass = np.ones((PX, PX), bool)
    for r in BAR_U:
        glass[r:r + 3] = False
    glass_fill(tex, glass, rng, slant=0.8, roof=True)
    for c in (16, 48):                                               # laps: pane over pane
        tex[glass[:, c], c, :3] *= 0.86
        tex[glass[:, c], c, 3] = np.minimum(255, tex[glass[:, c], c, 3] + 40)
    for r in BAR_U:
        tex[r:r + 3, :, :3] = ALU * W.TOP_LIGHT
        tex[r + 2, :, :3] = ALU_SHADE
        tex[r:r + 3, :, 3] = 255
    ys, xs = np.mgrid[0:256, 0:128] + 0.5
    d, sm = (xs - 63) / PX, (ys - 192) / (PX / 2)                    # wx - wy, wx + wy
    wx, wy = (sm + d) / 2, (sm - d) / 2
    across, al = (wy, wx) if along == "x" else (wx, wy)
    r = np.clip(np.floor(across * PX), 0, PX - 1).astype(int)
    c = np.clip(np.floor(al * PX), 0, PX - 1).astype(int)
    out = tex[r, c]
    out[mask[..., 3] == 0] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


# ---- the sheet ----------------------------------------------------------------------------------
def kit() -> list:
    rng = np.random.default_rng(1990)
    glazed = {"W": glazing("glazed", rng), "N": glazing("glazed", rng)}
    dwarf = {"W": glazing("dwarf", rng), "N": glazing("dwarf", rng)}
    dtex = {k: door_texture(np.random.default_rng(42), w) for k, w in DOOR_W.items()}   # the same panes shut and open
    tiles = []
    for name, like in SLOTS:
        if name is None:
            tiles.append(None)
            continue
        vs, vi = like.rsplit("_", 1)
        mask = WK.vanilla_tile(vs, int(vi))
        if name.startswith("door_") and not name.startswith("door_frame"):
            leaf = door(name[5:], dtex)
            leaf[mask[..., 3] == 0] = 0       # inside vanilla's door outline: its depth picture is the leaf's
            tiles.append(leaf)
        elif name.startswith("roof_"):
            tiles.append(roof(mask, name[-1], rng))
        else:
            dw = name.startswith("dwarf")
            tiles.append(paint(mask, dwarf if dw else glazed, post=name in ("post", "dwarf_post"),
                               post_to=CILL if dw else None))
    return tiles


def write() -> list:
    tiles = kit()
    blank = np.zeros((256, 128, 4), np.uint8)
    F.write_sheet(sheet_file(SHEET + ".png"), [t if t is not None else blank for t in tiles])
    with open(sheet_file(SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump([slot_entry(n, like) for n, like in SLOTS], f)
    return tiles


# ---- previews -----------------------------------------------------------------------------------
def _floor(sheet: str, idx: int) -> Image.Image:
    return Image.fromarray(F.sheet_tile(sheet_file(sheet + ".png"), idx))


def _plant(rng, tall: float) -> Image.Image:
    """A tomato plant on its cane for the preview (not a sheet piece): leafy blobs up a stem."""
    img = np.zeros((256, 128, 4), np.uint8)
    top = 192 - int(tall * PX)
    img[top:192, 63:65] = (196, 168, 112, 255)                      # the cane
    for _ in range(26):
        y = int(rng.uniform(top + 4, 186))
        x = 64 + int(rng.normal(0, 6))
        r = rng.uniform(3, 6)
        yy, xx = np.ogrid[0:256, 0:128]
        blob = (yy - y) ** 2 + ((xx - x) * 0.8) ** 2 <= r * r
        tone = np.array((60, 100, 46)) * rng.uniform(0.75, 1.2)
        img[blob] = np.append(np.clip(tone, 0, 255), 255).astype(np.uint8)
    for _ in range(5):
        y, x = int(rng.uniform(top + 30, 180)), 64 + int(rng.normal(0, 5))
        img[y:y + 3, x:x + 3] = (198, 44, 30, 255)
    return Image.fromarray(img)


def greenhouse_scene(tiles, dwarf=False, open_door=False, with_roof=True, gw=3, gl=4) -> Image.Image:
    """A gw x gl greenhouse on grass, door in the middle of its south end (the camera's side),
    roof one level up (192 px), drawn in the game's order: floors, then square by square from
    the back, then the level above."""
    grass, slabs = _floor("blends_natural_uk_01", 16), _floor("floors_garden_uk_01", 4)
    pad = 2
    nx, ny = gw + 2 * pad, gl + 2 * pad
    wimg, himg = (nx + ny) * 64 + 128, (nx + ny) * 32 + 256 + 192
    img = Image.new("RGBA", (wimg, himg), (58, 74, 56, 255))
    ox, oy = ny * 64, 192
    at = lambda x, y, z=0: (ox + (x - y) * 64 - 64, oy + (x + y) * 32 - z * 192)
    T = [Image.fromarray(t) if t is not None else None for t in tiles]
    W_, N_ = (6, 7) if dwarf else (0, 1)
    dx = gw // 2
    rng = np.random.default_rng(3)
    objs = {}                                                        # (x, y) -> sprites, in order
    for y in range(gl + 1):
        for x in range(gw + 1):
            west_wall = y < gl and x in (0, gw)
            north_wall = x < gw and y in (0, gl)
            if x == 0 and y == 0:
                objs[(x, y)] = [T[14 if dwarf else 2]]
            elif x == dx and y == gl:
                objs[(x, y)] = [T[5], T[11] if open_door else T[9]]
            elif west_wall and north_wall:
                objs[(x, y)] = [T[W_], T[N_]]
            elif west_wall:
                objs[(x, y)] = [T[W_]]
            elif north_wall:
                objs[(x, y)] = [T[N_]]
    objs.setdefault((gw, gl), []).append(T[15 if dwarf else 3])     # the south-east post
    for y in range(gl):                                              # tomatoes along both sides
        for x in (0, gw - 1):
            objs.setdefault((x, y), []).append(_plant(rng, rng.uniform(1.0, 1.5)))
    for y in range(-pad, gl + pad):
        for x in range(-pad, gw + pad):
            inside = 0 <= x < gw and 0 <= y < gl
            img.alpha_composite(slabs if inside else grass, at(x, y))
    for s in sorted(objs, key=lambda k: (k[0] + k[1], k[0])):
        for spr in objs[s]:
            img.alpha_composite(spr, at(*s))
    if with_roof:
        for y in range(gl):
            for x in range(gw):
                img.alpha_composite(T[13], at(x, y, 1))
    return img


def _content_box(img: Image.Image, margin: int = 24):
    """The scene's drawn part (not the plain background), with a margin."""
    a = np.asarray(img)[..., :3].astype(int)
    ys, xs = np.nonzero(np.abs(a - np.array((58, 74, 56))).sum(-1) > 6)
    return (max(0, xs.min() - margin), max(0, ys.min() - margin),
            min(img.width, xs.max() + margin), min(img.height, ys.max() + margin))


def previews(tiles) -> None:
    os.makedirs(PREVIEW, exist_ok=True)
    scenes = [greenhouse_scene(tiles), greenhouse_scene(tiles, dwarf=True, open_door=True),
              greenhouse_scene(tiles, with_roof=False), greenhouse_scene(tiles, dwarf=True, with_roof=False)]
    scenes = [s.crop(_content_box(s)) for s in scenes]
    w = sum(s.width for s in scenes)
    whole = Image.new("RGBA", (w, max(s.height for s in scenes)), (58, 74, 56, 255))
    x = 0
    for s in scenes:
        whole.alpha_composite(s, (x, 0))
        x += s.width
    whole.save(os.path.join(PREVIEW, "greenhouse_kit.png"))
    # each piece alone, on a grass square (the roofs too: grass reads through the glass)
    grass = _floor("blends_natural_uk_01", 16)
    sheet = Image.new("RGBA", (8 * 128, 2 * 256), (58, 74, 56, 255))
    for k, t in enumerate(tiles):
        pos = ((k % 8) * 128, (k // 8) * 256)
        sheet.alpha_composite(grass, pos)
        if t is not None:
            sheet.alpha_composite(Image.fromarray(t), pos)
    sheet.save(os.path.join(PREVIEW, "greenhouse_kit_pieces.png"))


def main() -> None:
    tiles = write()
    previews(tiles)
    print("wrote", sheet_file(SHEET + ".png"))


if __name__ == "__main__":
    main()
