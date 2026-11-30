"""A pavement's surface, from OSM's own tags (2026-10-29: the UK pavement sets,
asset_creator/Tile_creator/src/pavements.py).

The hand-over (handover.repaint) writes a surface code a square into <map>_roadside.npz
("surface"): on the pavement, from the sidewalk way mapped beside it or the road's
sidewalk:surface; on a pedestrian street or square and on a carriageway of setts, from
that way's own surface. Never from the area a street is in (no zonal guessing). The
pavement stays PALE_CONCRETE on the ground for every step until Build;
streets/pavement_surfaces.py paints the surfaces after it, and kerbs.py lays each
surface's own overlay beside an angled kerb.

(Not in roadside.py: that file is part of the routing's fingerprint, ROUTING_CODE.)
"""
from __future__ import annotations

import numpy as np

# A pavement's surface (2026-10-29: the UK pavement sets, asset_creator/Tile_creator/src/
# pavements.py), from OSM's own tags only - the sidewalk way's surface, or the road's
# sidewalk:surface - never from the area it is in. A code a square: 0 nothing said, then
# SURFACES' order. Its ground colour (pz_colors) and its kerb-side overlay sheet (kerbs.py).
# Painted by streets/pavement_surfaces.py after Build; every step before it reads the
# pavement as PALE_CONCRETE.
SURFACES = [   # (code, name, pz_colors name, kerb-side overlay sheet)
    (1, "flags", "PALE_CONCRETE", "street_curbs_uk_01_blend_pavement"),
    (2, "tarmac", "FOOTWAY_TARMAC", "street_curbs_uk_01_blend_footway"),
    (3, "block_red", "BLOCK_RED", "street_curbs_uk_01_blend_block_red"),
    (4, "block_buff", "BLOCK_BUFF", "street_curbs_uk_01_blend_block_buff"),
    (5, "setts", "SETTS", "street_curbs_uk_01_blend_setts"),
    (6, "york", "YORK_STONE", "street_curbs_uk_01_blend_york"),
]
SURFACE_CODE = {name: code for code, name, _c, _s in SURFACES}
BLOCK_SHAPES = ("rectangle", "rectangular", "herringbone", "brick", "interlocking", "block")
STONE = ("stone", "sandstone", "natural_stone", "yorkstone", "york_stone", "granite_flags")
BUFF = ("buff", "yellow", "beige", "sand", "cream", "light_brown")


def surface_of(tags: dict, precinct: bool = False, key: str = "surface") -> int:
    """The SURFACES code for a way's `key` (surface, or a road's sidewalk:surface) and its
    paving tags; 0 when it says nothing we draw. precinct: a pedestrian street or area,
    whose paving with no material said is buff blocks (the precincts' mix), a pavement's
    blocks red unless a colour says buff.
      asphalt -> tarmac; sett, cobblestone -> setts; brick, or paving_stones laid as
      blocks (paving_stones:shape / :pattern) -> blocks; paving_stones of stone or
      sandstone (paving_stones:material, material) -> York stone; other paving -> flags."""
    s = (tags.get(key) or "").lower()
    if not s:
        return 0
    if s in ("asphalt", "tarmac"):
        return SURFACE_CODE["tarmac"]
    if s in ("sett", "cobblestone", "unhewn_cobblestone", "cobblestone:flattened"):
        return SURFACE_CODE["setts"]
    material = (tags.get("paving_stones:material") or tags.get("material") or "").lower()
    shape = " ".join((tags.get(k) or "").lower() for k in ("paving_stones:shape", "paving_stones:pattern", "pattern"))
    colour = " ".join((tags.get(k) or "").lower() for k in ("paving_stones:colour", "colour", "surface:colour"))
    if s == "paving_stones" and material in STONE:
        return SURFACE_CODE["york"]
    if s == "brick" or (s == "paving_stones" and any(w in shape for w in BLOCK_SHAPES)):
        buff = any(w in colour for w in BUFF) or (precinct and not colour)
        return SURFACE_CODE["block_buff" if buff else "block_red"]
    if s == "paving_stones" and precinct and not material:
        return SURFACE_CODE["block_buff"]          # a precinct's paving, nothing more said: buff blocks
    if s in ("paving_stones", "paved", "concrete", "concrete:plates"):
        return SURFACE_CODE["flags"]
    return 0


def road_sidewalk_surface(tags: dict) -> int:
    """A road's sidewalk:surface (or :both / :left / :right - one surface for both sides)."""
    for key in ("sidewalk:surface", "sidewalk:both:surface", "sidewalk:left:surface", "sidewalk:right:surface"):
        if tags.get(key):
            return surface_of(tags, key=key)
    return 0


SIDEWALK_REACH = 3           # tiles from a mapped sidewalk's line to the pavement squares it says the surface of
PATH_M = 2.5                 # metres: a footway or path as Generate draws it (rendering/widths.py paved_path)
PEDESTRIAN_M = 9.0           # ...and a pedestrian street (its "pedestrian")
PATHS = ("footway", "path", "cycleway", "steps", "bridleway")
END_REACH = 10               # tiles: a pedestrian street's end carried on to the road it meets (the roads moved)
MIN_PEDESTRIAN = 3           # tiles: the narrowest pedestrian street drawn
# A pavement OSM says nothing about (user, 2026-11-02: "the asphalt one should be the default
# especially outside of towns"): tarmac, but flags in a town centre - within CENTRE_REACH tiles
# of CENTRE_MIN shops, pubs, cafes, offices and the like, or on retail or commercial land.
CENTRE_REACH = 40
CENTRE_MIN = 3
CENTRE_AMENITY = ("restaurant", "fast_food", "cafe", "pub", "bar", "bank", "pharmacy", "post_office",
                  "library", "dentist", "doctors", "ice_cream", "marketplace")


def centre_mask(feats, to_px, H: int, W: int) -> np.ndarray:
    """The squares of a town centre (CENTRE_REACH, CENTRE_MIN): where flags are the pavement."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    count = np.zeros((H, W), np.float32)
    land = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(land)
    for f in feats:
        t = f.tags
        if f.kind == "node" and f.geometry and (t.get("shop") or t.get("office") or t.get("craft")
                                                or t.get("amenity") in CENTRE_AMENITY):
            x, y = to_px(*f.geometry[0])
            if 0 <= x < W and 0 <= y < H:
                count[int(y), int(x)] += 1
        elif f.kind == "way" and t.get("landuse") in ("retail", "commercial") and len(f.geometry) >= 3:
            d.polygon([to_px(la, lo) for la, lo in f.geometry], fill=1)
    near = ndimage.uniform_filter(count, size=2 * CENTRE_REACH + 1, mode="constant") * (2 * CENTRE_REACH + 1) ** 2
    return (near >= CENTRE_MIN - 0.01) | (np.array(land, np.uint8) > 0)


def _width_m(tags) -> float | None:
    try:
        return float(str(tags.get("width") or tags.get("est_width") or "").split()[0])
    except (ValueError, IndexError):
        return None


def fit_pedestrian(pts, tags, mpt, road_near, building_dist) -> tuple[list, float]:
    """A pedestrian street's line and width on this map (2026-10-29, West Street, Odiham):
    each end carried on to the nearest road square within END_REACH (the road it meets in
    OSM was moved by the routing, the street was not), and its width the width tag's, else
    the gap between the buildings either side (twice the median distance from its line to
    the nearest building), at most Generate's PEDESTRIAN_M, at least MIN_PEDESTRIAN."""
    pts = list(pts)
    if road_near is not None:
        dist, (iy, ix) = road_near
        H, W = dist.shape
        for k in (0, -1):
            x, y = int(pts[k][0]), int(pts[k][1])
            if 0 <= y < H and 0 <= x < W and 0 < dist[y, x] <= END_REACH:
                p = (float(ix[y, x]) + 0.5, float(iy[y, x]) + 0.5)
                pts = [p] + pts if k == 0 else pts + [p]
    top = PEDESTRIAN_M / mpt + 1
    w = _width_m(tags)
    if w:
        return pts, float(np.clip(w / mpt, MIN_PEDESTRIAN, top))
    if building_dist is None:
        return pts, top
    H, W = building_dist.shape
    d = []
    for a, b in zip(pts, pts[1:]):
        steps = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1])))
        for t in np.linspace(0, 1, steps + 1):
            x, y = int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t)
            if 0 <= y < H and 0 <= x < W:
                d.append(building_dist[y, x])
    if not d:
        return pts, top
    return pts, float(np.clip(2 * np.median(d) - 1, MIN_PEDESTRIAN, top))


def _closed(f) -> bool:
    g = f.geometry
    return len(g) >= 4 and tuple(g[0]) == tuple(g[-1])


def paint(feats, to_px, links, link_at, pave, road, mpt: float, building=None) -> tuple[np.ndarray, dict, np.ndarray]:
    """(a surface code a square, a tally, the pedestrian streets' and squares' squares - wall-
    to-wall paving, which pavement_surfaces.py paints over grass too). feats: the OSM features; to_px(lat, lon): a point
    on this map's tiles, moved with the roads as Generate moves everything else; link_at:
    each square's nearest road square's link; pave, road: the hand-over's pavement and
    carriageway masks. In order, a later one winning:
    1. a pavement square: its link's road's sidewalk:surface;
    2. ...a mapped sidewalk (footway=sidewalk) within SIDEWALK_REACH: its surface;
    3. off the street, a footway, path or pedestrian street or square: its surface, where
       Generate drew it (paved, PATH_M wide, or the area; a pedestrian street as wide as
       its width tag or the buildings either side allow, its ends on the road it meets:
       fit_pedestrian; building: the buildings' squares, None before there are any);
    4. a carriageway square: setts where its road's surface is sett or cobblestone;
    5. a pavement square still unsaid: flags in a town centre (centre_mask), tarmac elsewhere."""
    from PIL import Image, ImageDraw
    H, W = pave.shape
    code = np.zeros((H, W), np.uint8)
    tally: dict = {}
    tags_of = {f.osm_id: f.tags for f in feats if f.kind == "way"}
    n = len(links)
    by_pave, by_road = np.zeros(n + 1, np.uint8), np.zeros(n + 1, np.uint8)
    for i, l in enumerate(links):
        for w in l.ways:
            t = tags_of.get(w) or {}
            by_pave[i] = by_pave[i] or road_sidewalk_surface(t)
            if surface_of(t) == SURFACE_CODE["setts"]:
                by_road[i] = SURFACE_CODE["setts"]
    la = np.where(link_at >= 0, link_at, n)
    code[pave] = by_pave[la[pave]]

    def drawn(items) -> np.ndarray:
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)
        for pts, c, width, area in items:
            if area and len(pts) >= 3:
                d.polygon(pts, fill=int(c))
            elif len(pts) >= 2:
                d.line(pts, fill=int(c), width=max(1, int(round(width))), joint="curve")
        return np.array(img, np.uint8)

    from scipy import ndimage
    road_near = ndimage.distance_transform_edt(~road, return_indices=True) if road.any() else None
    building_dist = ndimage.distance_transform_edt(~building.astype(bool))         if building is not None and building.any() else None
    sidewalks, others, precincts = [], [], []
    for f in feats:
        t = f.tags
        h = (t.get("highway") or "").lower()
        if f.kind != "way" or len(f.geometry) < 2:
            continue
        sub = (t.get("footway") or t.get("path") or t.get("cycleway") or "").lower()
        pedestrian = h == "pedestrian" or (t.get("area:highway") or "").lower() == "pedestrian" \
            or t.get("place") == "square"
        if not (h in PATHS or pedestrian) or sub == "crossing":
            continue
        c = surface_of(t, precinct=pedestrian)
        if not c:
            continue
        pts = [to_px(la_, lo) for la_, lo in f.geometry]
        if sub == "sidewalk":
            sidewalks.append((pts, c, 2 * SIDEWALK_REACH + 1, False))
        else:
            area = pedestrian and (_closed(f) or t.get("area") == "yes")
            if pedestrian and not area:
                pts, width = fit_pedestrian(pts, t, mpt, road_near, building_dist)
                precincts.append((pts, c, width, False))
            else:
                (precincts if pedestrian else others).append((pts, c, (PEDESTRIAN_M if pedestrian else PATH_M) / mpt + 1,
                                                              area))
        tally[f"{'sidewalk' if sub == 'sidewalk' else 'pedestrian' if pedestrian else 'path'} ways"] = \
            tally.get(f"{'sidewalk' if sub == 'sidewalk' else 'pedestrian' if pedestrian else 'path'} ways", 0) + 1
    if sidewalks:
        s = drawn(sidewalks)
        on = pave & (s > 0)
        code[on] = s[on]
    precinct = np.zeros((H, W), bool)
    for items, ped in ((others, False), (precincts, True)):
        if items:
            o = drawn(items)
            on = ~pave & ~road & (o > 0)
            code[on] = o[on]
            if ped:
                precinct = on
    rs = road & (by_road[la] > 0)
    code[rs] = by_road[la[rs]]
    # a pavement nothing said of: flags in a town centre, tarmac elsewhere (CENTRE_REACH)
    unsaid = pave & (code == 0)
    if unsaid.any():
        centre = centre_mask(feats, to_px, H, W)
        code[unsaid & centre] = SURFACE_CODE["flags"]
        code[unsaid & ~centre] = SURFACE_CODE["tarmac"]
        tally["pavement by default: flags (town centre)"] = int((unsaid & centre).sum())
        tally["pavement by default: tarmac"] = int((unsaid & ~centre).sum())
    for c, name, _col, _sheet in SURFACES:
        tally[name] = int((code == c).sum())
    return code, tally, precinct
