"""KnoxMap UK: the car parks Building_types laid out (carparks/car_parks.py, PLAN K) in Build.

`<map>_car_parks.json` holds their loose tiles - bay lines, hatching, zebras, lamps, trolley
parks, recycling - and their bays. Build lays the tiles as it lays its other loose pieces
(structures.pack_loose), and its ParkingStall zones over those car parks are the bays: its own
grid over a car park's bounding box (build.car_park_stalls) is dropped there, so vehicles spawn
in the painted bays and nowhere else in them.
"""
from __future__ import annotations

import os

import knoxfiles


def _load(out_dir: str, map_name: str) -> dict:
    path = os.path.join(out_dir, f"{map_name}_car_parks.json")
    if not os.path.exists(path):
        return {}
    return knoxfiles.read(path, "the car parks") or {}


def place(out_dir: str, map_name: str, bdir: str, occupied) -> list:
    """The car parks' loose tiles as lots of their own; a piece of furniture only on a square
    nothing stands on yet (`occupied`, Build's [y, x] map of them), which it then takes."""
    from .structures import pack_loose
    H, W = occupied.shape
    tiles = []
    for t in _load(out_dir, map_name).get("tiles", []):
        x, y = t[0], t[1]
        if not (0 <= x < W and 0 <= y < H):
            continue
        if t[3] in ("Furniture", "Furniture2"):
            if occupied[y, x]:
                continue
            occupied[y, x] = True
        tiles.append(t)
    if tiles:
        print(f"car parks             : {len(tiles)} loose tiles")
    return pack_loose(bdir, map_name, "car_parks", tiles) if tiles else []


def zones(out_dir: str, map_name: str, zones: list) -> list:
    """`zones` with the ParkingStall zones inside a laid-out car park's box replaced by its bays."""
    from .world import Zone
    data = _load(out_dir, map_name)
    boxes = data.get("solved") or []
    if not boxes:
        return zones

    def inside(z):
        return any(x0 <= z.tile_x and z.tile_x + z.width <= x1 and y0 <= z.tile_y and z.tile_y + z.height <= y1
                   for x0, y0, x1, y1 in boxes)
    kept = [z for z in zones if z.kind != "ParkingStall" or not inside(z)]
    bays = [Zone("ParkingStall", s["x"], s["y"], s["w"], s["h"]) for s in data.get("stalls", [])]
    return kept + bays
