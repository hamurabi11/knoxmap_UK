"""Front garden railings on a brick dwarf wall, a brick pier and an iron gate: walls_garden_uk_02.

    python uk_railings.py   -> build/sheets/walls_garden/walls_garden_uk_02.png (+ DEPTH_),
                               build/preview/railings_uk_sheet.png, railings_uk_scene.png

The front boundary of a Georgian or early Victorian town terrace and its cottages (Church Street,
Alton, opposite St Lawrence: the user's Street View, 2026-11-16): a low red-brick dwarf wall, five
courses and a brick-on-edge coping (about 0.48 m), with black wrought-iron railings leaded into the
coping - square bars at 0.125 m with spear finials over a top rail, a bottom rail just above the
coping, a stouter standard every two metres - a square brick pier with a projecting cap at the
end of a run and beside the gate, and a railing gate between the piers.

Built as uk_fences.py builds a fence: boxes along the line, each face drawn by walls.py's projector
(64 px a metre, lit as the garden walls). The brick is walls.py's (the same faces and mortar as the
low garden wall, uk_brick_low, so the two meet), a shade older; the iron vanilla's black metal fence
(fencing_01) lifted a little so it reads against shade, at flags.LEVEL of the way to the photo's.

Pieces (walls_garden_uk_02, Build's order as knoxbuild/fences.py STYLES):
  0 west (a standard at its start)   1 west (bars only)   2 north (standard)   3 north (bars only)
  4 corner (both arms, a standard at the corner)        5 pier (brick, capped)
  8 gate west, closed   9 gate north, closed   10 gate west, open   11 gate north, open
  (vanilla's fence gate's layout, fixtures_doors_fences_01_0-3: the open west leaf lies along the
  north edge, the open north leaf along the west edge).
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

import flags
import floor_tiles as F
import uk_fences as UF
import walls as W
from sheet_paths import sheet_file

SHEET = "walls_garden_uk_02"
COURSES = 5                       # brick courses under the coping (75 mm each)
WALL_H = (COURSES * W.COURSE + W.COPING_H) / W.PX         # m: the dwarf wall with its coping (~0.48)
T = W.T / W.PX                    # m: one brick thick, as the garden walls
LINE = T / 2                      # the railing stands on the coping's middle
RAIL_TOP = 1.13                   # m: the top rail's top (review: the photo's railing ~1.7x the wall)
FINIAL = 1.20                     # m: the spear points, level with the pier's top
PIER = 0.34                       # m: a brick and a half square
PIER_H = 1.14                     # m: the pier's brick, then its cap
PIER_AT = LINE - PIER / 2         # m: the pier centred on the wall's line at the square's corner
CAP_OVER, CAP_H = 0.03, 0.06      # m: the cap's overhang each side, its depth
BRICK_AGE = 0.84                  # the dwarf wall a shade darker than the garden wall (photo: older, in shade)

# Iron: vanilla's black metal fence (fencing_01, measured 30 30 31) and the photo's railings in sun
# (the user's Street View: 52 50 48 on the lit bars), LEVEL of the way.
VANILLA_IRON = np.array([30.0, 30.0, 31.0])
PHOTO_IRON = np.array([52.0, 50.0, 48.0])
IRON = VANILLA_IRON + (PHOTO_IRON - VANILLA_IRON) * flags.LEVEL


def tex_bars(px, hpx, rng, base) -> np.ndarray:
    """Railing bars, 2 px (lit, shaded) every 10 px (0.16 m, the photo's), each topped by a spear 3 px wide: rows
    from the top - the point, the head, its neck, then the bar down to the foot."""
    a = np.zeros((hpx, px))
    rgb = np.zeros((hpx, px, 3)) + base
    for x0 in range(3, px, 10):
        if x0 + 1 >= px:
            break
        a[0, x0:x0 + 1] = 255                                  # the point
        a[1:3, max(0, x0 - 1):x0 + 3] = 255                    # the spear's head
        a[3:, x0:x0 + 2] = 255                                 # the bar
        rgb[:, x0] *= 1.6                                      # its lit side
        rgb[1:3, max(0, x0 - 1)] *= 1.3
    return np.dstack([np.clip(rgb, 0, 255), a])


tex_bars.see_through = True


def tex_gate_bars(px, hpx, rng, base) -> np.ndarray:
    """A gate leaf's bars: as the railing's, a bar every 8 px from the hinge's side."""
    return tex_bars(px, hpx, rng, base)


tex_gate_bars.see_through = True


def tex_iron(px, hpx, rng, base) -> np.ndarray:
    """A rail or a standard: black iron, a lit arris along its top."""
    t = UF.tex_plain(px, hpx, rng, base, 0.02)
    t[:1, :, :3] = np.clip(t[:1, :, :3] * 1.5, 0, 255)
    return t


def railing(out, dep, p0, p1, rng, standard: bool) -> None:
    """The railing along p0-p1 (square coordinates) on the dwarf wall's coping: bars, the bottom
    and top rails, a standard at p0 if asked - drawn far to near into `out`."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    seg = p1 - p0
    L = float(np.hypot(*seg))
    d = seg / L
    n = np.array([d[1], -d[0]])
    grow = 1.5 / W.PX
    start = p0 - d * grow
    parts = [((p0 + seg / 2) @ (1, 1) - 0.002, (start, d, n, L + 2 * grow, 0.014, WALL_H, FINIAL, tex_bars, IRON)),
             ((p0 + seg / 2) @ (1, 1), (start, d, n, L + 2 * grow, 0.02, WALL_H + 0.03, WALL_H + 0.055, tex_iron, IRON)),
             ((p0 + seg / 2) @ (1, 1) + 0.001, (start, d, n, L + 2 * grow, 0.022, RAIL_TOP - 0.03, RAIL_TOP, tex_iron, IRON))]
    if standard:
        w = 0.03
        parts += [(p0 @ (1, 1) + 0.002, (p0 - d * w / 2, d, n, w, w, WALL_H, FINIAL + 0.02, tex_iron, IRON * 1.1)),
                  (p0 @ (1, 1) + 0.003, (p0 - d * 0.025, d, n, 0.05, 0.05, FINIAL + 0.02, FINIAL + 0.06, tex_iron, IRON * 1.2))]
    for _k, (pp, dd, nn, w, t, z0, z1, fn, base) in sorted(parts, key=lambda kv: kv[0]):
        UF._box(out, dep, pp, dd, nn, w, t, z0, z1, fn, base, rng)


def _over(dst, ddep, src, sdep) -> None:
    """`src` laid over `dst` (and its depth) where it has pixels."""
    m = src[..., 3] > 0
    dst[m] = src[m]
    ddep[m] = sdep[m]


def wall_piece(kind: str, faces, mortar, rng, dep) -> np.ndarray:
    """A dwarf wall with its railing: west, north (standard or not) or corner."""
    base_kind = "corner" if kind == "corner" else kind.split("_")[0]
    out = W.piece(base_kind, COURSES, faces, mortar, rng, dep)
    rail = np.zeros_like(out)
    rdep = np.full(dep.shape, np.nan)
    standard = not kind.endswith("_bare")
    if base_kind == "west":
        railing(rail, rdep, (LINE, 0), (LINE, 1), rng, standard)
    elif base_kind == "north":
        railing(rail, rdep, (0, LINE), (1, LINE), rng, standard)
    else:                                                      # corner: west arm, then north (nearer)
        railing(rail, rdep, (LINE, LINE), (LINE, 1), rng, False)
        north = np.zeros_like(out)
        ndep = np.full(dep.shape, np.nan)
        railing(north, ndep, (LINE, LINE), (1, LINE), rng, True)
        _over(rail, rdep, north, ndep)
    _over(out, dep, rail, rdep)
    return out


def pier(faces, mortar, rng, dep) -> np.ndarray:
    """A square brick pier at the square's corner (where Build lays a post), its cap a course of
    brick-on-edge projecting all round and a weathered top."""
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    pw, ppx = PIER, round(PIER * W.PX)
    o = PIER_AT                                                # its NW corner (off the square: centred on the line)
    courses = round((PIER_H - W.COPING_H / W.PX) * W.PX / W.COURSE)
    H = (courses * W.COURSE + W.COPING_H) / W.PX
    tex = W.face_texture(ppx, courses, faces, mortar, rng)
    W._draw(out, (o + pw, o, H), (0, pw, 0), (0, 0, -H), tex, W.EAST_LIGHT, depth=dep)
    W._draw(out, (o, o + pw, H), (pw, 0, 0), (0, 0, -H), W.face_texture(ppx, courses, faces, mortar, rng, shift=4), 1.0,
            depth=dep)
    # the cap: projecting all round
    c0, c1 = o - CAP_OVER, o + pw + CAP_OVER
    cw, cpx, hpx = c1 - c0, round((c1 - c0) * W.PX), round(CAP_H * W.PX)
    cap_col = np.mean([f.reshape(-1, 3).mean(0) for f in faces], 0) * 0.86
    cap = np.tile(cap_col, (hpx, cpx, 1)) + rng.normal(0, 3, (hpx, cpx, 1))
    for u in range(0, cpx, W.COPING_W):                        # the joints of its brick-on-edge
        cap[:, u] = mortar * 0.9
    cap[-1:] *= 0.7                                            # the shadow line under the drip
    top = H + CAP_H
    W._draw(out, (c1, c0, top), (0, cw, 0), (0, 0, -CAP_H), cap, W.EAST_LIGHT, depth=dep)
    W._draw(out, (c0, c1, top), (cw, 0, 0), (0, 0, -CAP_H), cap, 1.0, depth=dep)
    top_tex = np.tile(cap_col * 1.04, (cpx, cpx, 1)) + rng.normal(0, 3, (cpx, cpx, 1))
    for u in range(0, cpx, W.COPING_W):
        top_tex[:, u] = mortar * 0.9
    W._draw(out, (c0, c0, top), (cw, 0, 0), (0, cw, 0), top_tex, W.TOP_LIGHT, depth=dep)
    UF._shadow(out, (o, o + pw), (o + pw, o + pw), dep)
    UF._shadow(out, (o + pw, o), (o + pw, o + pw), dep)
    return out


def gate(edge: str, rng, dep) -> np.ndarray:
    """A railing gate one square wide on the wall's line: a stouter stile at each side, bottom,
    middle and top rails, bars with spears; `edge` "west" (along y) or "north" (along x)."""
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    # between the piers: from the face of the one at this square's corner to the next one's
    g0, g1 = PIER_AT + PIER + 0.01, 1 + PIER_AT - 0.01
    p0, p1 = ((LINE, g0), (LINE, g1)) if edge == "west" else ((g0, LINE), (g1, LINE))
    p0, p1 = np.array(p0), np.array(p1)
    seg = p1 - p0
    L = float(np.hypot(*seg))
    d = seg / L
    n = np.array([d[1], -d[0]])
    parts = [(0.0, (p0, d, n, L, 0.014, 0.08, FINIAL, tex_gate_bars, IRON)),
             (0.1, (p0, d, n, L, 0.024, 0.08, 0.12, tex_iron, IRON)),
             (0.1, (p0, d, n, L, 0.02, 0.60, 0.63, tex_iron, IRON)),
             (0.1, (p0, d, n, L, 0.024, RAIL_TOP - 0.035, RAIL_TOP, tex_iron, IRON))]
    for k, at in enumerate((p0, p1 - d * 0.035)):              # the stiles, hinge and latch
        parts.append((0.2 + k * 0.1, (at, d, n, 0.035, 0.035, 0.03, RAIL_TOP + 0.02, tex_iron, IRON * 1.1)))
    for _k, (pp, dd, nn, w, t, z0, z1, fn, base) in sorted(parts, key=lambda kv: kv[0]):
        UF._box(out, dep, pp, dd, nn, w, t, z0, z1, fn, base, rng)
    UF._shadow(out, p0, p1, dep)
    return out


def build() -> tuple[list, list]:
    rng = np.random.default_rng(23)
    faces, _photo_mortar = W.brick_library(rng)
    faces = [f * BRICK_AGE for f in W.styled(faces, flags.LEVEL)]
    mortar = W.MORTAR * 0.85                                   # joints less of a grid (review)
    tiles, depths = [], []

    def add(fn, *args):
        dep = np.full((F.TILE_H, F.TILE_W), np.nan)
        tiles.append(fn(*args, dep))
        depths.append(W.depth_tile(tiles[-1], dep))

    for kind in ("west", "west_bare", "north", "north_bare", "corner"):
        add(wall_piece, kind, faces, mortar, rng)
    add(pier, faces, mortar, rng)
    tiles += [None, None]
    depths += [None, None]
    for edge in ("west", "north", "north", "west"):            # closed W, closed N, open W (on the north edge), open N
        add(gate, edge, rng)
    tiles += [None] * 4
    depths += [None] * 4
    return tiles, depths


def scene(tiles, path) -> None:
    """A row of front gardens as on Church Street: the railings along the pavement with a pier
    and gate at each house, a side railing between gardens, on grass behind flags; vanilla's low
    brick wall and black railings in front for comparison."""
    flags_file = sheet_file("blends_street_uk_01.png")
    pave = F.sheet_tile(flags_file, 0) if os.path.exists(flags_file) else \
        F.sheet_tile(os.path.join(flags.VANILLA, "blends_street_01.png"), 96)
    grass_file = sheet_file("blends_natural_uk_01.png")
    grass = F.sheet_tile(grass_file, 0) if os.path.exists(grass_file) else \
        F.sheet_tile(os.path.join(flags.VANILLA, "blends_natural_01.png"), 16)
    van = lambda s, i: F.sheet_tile(os.path.join(flags.VANILLA, s + ".png"), i)   # noqa: E731
    n = 14
    floor = {(x, y): grass if 2 <= y <= 5 and x <= 11 else pave for x in range(n) for y in range(n)}
    things = {}
    # the front, a north edge along y = 6 (the pavement south of it): gardens 0-4 and 6-10, gates at 5 and 11
    for x in range(0, 12):
        if x in (5, 11):
            things[(x, 6)] = [tiles[9] if x == 5 else tiles[11]]   # gate closed (north); at 11 open (on the west edge)
            continue
        things[(x, 6)] = [tiles[2 + (x % 2)]]
    for x in (5, 6, 11, 12):
        things.setdefault((x, 6), []).append(tiles[5])          # piers each side of the gates
    for y in (3, 4, 5):                                         # a side railing between the gardens (west edge at x 6)
        things[(6, y)] = [tiles[y % 2]] + things.get((6, y), [])
    things[(6, 2)] = [tiles[5]]
    # vanilla's, nearer
    for x in range(1, 5):
        things[(x, 10)] = [van("walls_exterior_house_low_01", 13)]
        things[(x + 6, 10)] = [van("fencing_01", 1)]
    things[(5, 10)] = [van("fixtures_doors_fences_01", 1)]
    w, h = n * 128, n * 64 + 192
    img = Image.new("RGBA", (w, h), (40, 40, 40, 255))
    order = sorted(floor, key=lambda p: (p[0] + p[1], p[0]))
    for x, y in order:
        img.alpha_composite(Image.fromarray(floor[(x, y)]), ((x - y) * 64 + (n - 1) * 64, (x + y) * 32))
    for x, y in order:
        for t in things.get((x, y), []):
            img.alpha_composite(Image.fromarray(t), ((x - y) * 64 + (n - 1) * 64, (x + y) * 32))
    img.save(path)
    bb = img.getbbox()
    img.crop((500, 300, 1500, 1000)).resize((2000, 1400), Image.NEAREST).save(path.replace(".png", "_zoom.png"))
    return bb


def main() -> None:
    tiles, depths = build()
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    F.write_sheet(sheet_file(SHEET + ".png"), tiles)
    F.write_sheet(sheet_file("DEPTH_" + SHEET + ".png"), depths)
    prev = os.path.join(flags.BUILD, "preview")
    os.makedirs(prev, exist_ok=True)
    sheet = Image.new("RGBA", (128 * 8, 256 * 2), (110, 130, 100, 255))
    for i, t in enumerate(tiles):
        sheet.alpha_composite(Image.fromarray(t if t is not None else blank), ((i % 8) * 128, (i // 8) * 256))
    sheet.resize((128 * 8 * 2, 256 * 2 * 2), Image.NEAREST).save(os.path.join(prev, "railings_uk_sheet.png"))
    scene(tiles, os.path.join(prev, "railings_uk_scene.png"))
    print("wrote", SHEET, sum(t is not None for t in tiles), "pieces")


if __name__ == "__main__":
    main()
