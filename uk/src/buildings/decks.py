"""A superstore's car park deck, cut out of its outline (LOG 2026-11-13 #4).

    python decks.py <knoxmap map dir> <area data dir> [--dry]     # after shops.py, before plots2.py

OSM draws some superstores as one outline over the store and its decked car park (a parking deck
on a lower level, built against the store): Waitrose in Alton, 85 x 63 tiles, of which the store
is 36 x 57 - Build made the whole outline shop floor and the car park was gone. The LiDAR tells
them apart: the deck's top stands DECK_M above the ground, the store's roof RISE_M or more above
that.

For each superstore (a supermarket of export_regional.SUPERSTORE_M2 or more, no homes) whose
outline is a quarter or more deck (DECK_M) under a store RISE_M higher: the deck is the outline's
deck-height squares (opened, its big parts), the store the rest of the outline. Sainsbury's in
Alton (one level, 4.6-8 m) is left whole. The building keeps the store's outline; the deck goes
on it as `knox_deck` (rings, lon/lat), which car_parks.py lays out as the store's own car park (its
ground: a surface car park until multi-storeys are built, BACKLOG) and export_regional faces the
store towards. A building already cut keeps its cut (the step can run again).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                          # src
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "regional"))

import roof_plan as R  # noqa: E402  (paths to KnoxMap, the LiDAR reader)
from export_regional import SUPERSTORE_M2, outline_m2  # noqa: E402

DECK_M = (2.5, 4.5)      # a deck's top above the ground: one level of parking under it
RISE_M = 3.0             # the store's roof (the rest's upper quartile) at least this above the deck
DECK_SHARE = 0.25        # of the outline, at least
DECK_MIN_TILES = 300
PIECE_MIN_TILES = 100    # a deck piece smaller than this stays with the store


def superstore(props, ft) -> bool:
    uses = props.get("knox_uses") or []
    return (props.get("knox_dwelling") == "shop" and any(u.get("shop") == "supermarket" for u in uses)
            and not props.get("knox_homes") and outline_m2(ft) >= SUPERSTORE_M2)


def split(ndsm: np.ndarray, mask: np.ndarray):
    """The deck's squares in the grid (the store is the rest of the outline), or None.

    The deck straight from the LiDAR's deck band, opened (specks, a ramp's edge out) and only its
    big parts: a box round the store's tall part took its low wings and with them deck columns."""
    h = np.nan_to_num(ndsm)
    low = mask & (h >= DECK_M[0]) & (h < DECK_M[1])
    high = mask & (h >= DECK_M[1])
    # Sainsbury's in Alton, one level at 4.6-8 m, has next to no deck band; Waitrose 41%
    if low.sum() < max(DECK_MIN_TILES, DECK_SHARE * mask.sum()) or high.sum() < DECK_MIN_TILES:
        return None
    if np.percentile(h[high], 75) - np.median(h[low]) < RISE_M:
        return None
    deck = ndimage.binary_opening(low, iterations=2)
    lab, n = ndimage.label(deck)
    for k in range(1, n + 1):
        if (lab == k).sum() < PIECE_MIN_TILES:
            deck[lab == k] = False
    if deck.sum() < max(DECK_MIN_TILES, DECK_SHARE * mask.sum()):
        return None
    return deck


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    map_dir, area = sys.argv[1], sys.argv[2]
    name = os.path.basename(os.path.normpath(map_dir))
    info = json.load(open(os.path.join(map_dir, f"{name}_info.json"), encoding="utf-8"))
    b = info["bbox"]
    proj = R.Projector.build(b["south"], b["west"], b["north"], b["east"], info["meters_per_tile"],
                             info.get("rotation") or 0.0, warp=info.get("warp"))
    bpath = os.path.join(map_dir, f"{name}_buildings.geojson")
    data = json.load(open(bpath, encoding="utf-8"))
    real = {}
    rpath = os.path.join(area, "buildings.geojson")
    if os.path.exists(rpath):
        real = {str(f["properties"]["osm_id"]): f for f in json.load(open(rpath, encoding="utf-8"))["features"]}
    stores = [ft for ft in data["features"] if ft["geometry"]["type"] == "Polygon"
              and superstore(ft["properties"], ft) and not ft["properties"].get("knox_deck")]
    kept = sum(1 for ft in data["features"] if ft["properties"].get("knox_deck"))
    if not stores:
        print(f"{name}: decks: none ({kept} cut before)")
        return 0
    # LiDAR for the whole map, as roof_plan.py reads it (the same box: its cached tiles)
    corners = [proj.to_latlon(x, y) for x, y in proj.border_px()]
    es, ns = zip(*[R.TO_BNG.transform(lon, lat) for lat, lon in corners])
    lidar = R.Lidar(area, (int(min(es)) - 5, int(min(ns)) - 5, int(max(es)) + 5, int(max(ns)) + 5))
    cut = 0
    for ft in stores:
        p = ft["properties"]
        tile_poly = Polygon([proj.to_px(lat, lon) for lon, lat in ft["geometry"]["coordinates"][0]]).buffer(0)
        rid = str(p.get("parent_osm_id") or p.get("osm_id"))
        real_poly = (Polygon([proj.to_px(lat, lon) for lon, lat in real[rid]["geometry"]["coordinates"][0]])
                     if rid in real and real[rid]["geometry"]["type"] == "Polygon" else tile_poly)
        got = R.read_lidar(proj, lidar, tile_poly, real_poly, p.get("lidar_frame"))
        if got is None:
            continue
        deck = split(got["ndsm"], got["mask"])
        if deck is None:
            continue
        gx, gy = got["x0"], got["y0"]
        ys, xs = np.nonzero(deck)
        cut_out = unary_union([box(gx + x, gy + y, gx + x + 1, gy + y + 1) for x, y in zip(xs, ys)])
        cut_out = cut_out.intersection(tile_poly).simplify(0.5)
        pieces = [g for g in getattr(cut_out, "geoms", [cut_out])
                  if g.geom_type == "Polygon" and g.area >= PIECE_MIN_TILES]
        if not pieces:
            continue
        store = tile_poly.difference(unary_union(pieces)).buffer(0)
        # no strip of store a square or two wide along the deck's edge (the deck band's opening
        # left the outline's edge row): the store opened, what it gives up the deck's
        store = store.buffer(-1.5, join_style=2).buffer(1.5, join_style=2).intersection(tile_poly)
        if store.geom_type == "MultiPolygon":       # the store is its main part; crumbs go
            store = max(store.geoms, key=lambda g: g.area)
        if store.is_empty or store.area < DECK_MIN_TILES:
            continue
        rest = tile_poly.difference(store)
        pieces = [g for g in getattr(rest, "geoms", [rest])
                  if g.geom_type == "Polygon" and g.area >= PIECE_MIN_TILES]
        if not pieces:
            continue
        # rings without holes (a hole in a deck - a stair core - stays deck)
        pieces = [Polygon(g.exterior) for g in pieces]
        ll = lambda poly: [[lon, lat] for lat, lon in (proj.to_latlon(x, y) for x, y in poly.exterior.coords)]  # noqa: E731
        ft["geometry"] = {"type": "Polygon", "coordinates": [ll(store)]}
        p["knox_deck"] = [ll(g) for g in pieces]
        p["knox_deck_note"] = (f"outline {round(tile_poly.area)} tiles: store {round(store.area)} "
                               f"{[round(v) for v in store.bounds]}, deck {round(sum(g.area for g in pieces))} "
                               f"in {len(pieces)} (LiDAR)")
        cut += 1
        print(f"  deck cut off {p.get('name') or p.get('osm_id')}: {p['knox_deck_note']}")
    if "--dry" not in sys.argv and cut:
        tmp = bpath + ".tmp"                 # whole or not at all
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, bpath)
    print(f"{name}: decks: {cut} superstores' car park decks cut from their outlines ({kept} before)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
