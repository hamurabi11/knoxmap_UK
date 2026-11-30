"""The pavements' own surfaces on the finished ground: the last ground pass, after Build.

    python pavement_surfaces.py <knoxmap map dir> [--dry-run]

Every step up to and including Build (kerbs.py, plots2.py, shops.py, knoxbuild's yards,
fences, pumps...) finds the pavement by its colour, PALE_CONCRETE, so the hand-over paints
every pavement that colour and keeps what each square is paved with apart, in
<map>_roadside.npz ("surface": roadgraph/surfaces.py, from OSM's surface tags). This step,
run after Build (uk_pipeline.py "surfaces"), paints those surfaces into <map>.bmp - the
ground the compile reads (Build makes it afresh from <map>_ground_base.bmp each time, so
this runs after every Build; run twice, the same):
- a pavement square (PALE_CONCRETE) takes its code, or, where kerbs.py made it pavement
  from road (it has none), the code of the nearest coded pavement square within FILL_REACH;
- a paved path or pedestrian street or square (PALE_CONCRETE or PAVING) its own code, and a
  pedestrian street or square (the "precinct" mask: wall-to-wall paving) over grass too,
  where a later step drew a lawn or verge over Generate's paving (West Street, Odiham's
  setts), never on a building's square;
- a carriageway square (tarmac) of a road of setts: SETTS.
Codes and colours: roadgraph/surfaces.SURFACES; the tiles: asset_creator/Tile_creator
(pavements.py, register.py SURFACE_RULES). Flags (code 1) stay PALE_CONCRETE. A map with
UK assets off is left alone (uk_pipeline skips the step).

Then the countryside's ground (country_ground.py): fields by their crop (CROME), margins,
gateway mud and farm tracks, on grass and the tracks' DIRT only.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                 # src: ukpaths, our packages
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from generator import pz_colors as C  # noqa: E402
from roadgraph import surfaces as SF  # noqa: E402

FILL_REACH = 2               # tiles: a pavement square with no code takes the nearest coded one's
ROAD = (C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT, C.DARK_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE)
COLOUR = {code: getattr(C, cname) for code, _n, cname, _s in SF.SURFACES}


def _is(img: np.ndarray, colours) -> np.ndarray:
    out = np.zeros(img.shape[:2], bool)
    for c in colours:
        out |= np.all(img == c, axis=-1)
    return out


GRASS = (C.DARK_GRASS, C.MEDIUM_GRASS, C.LIGHT_GRASS)


def recolour(ground: np.ndarray, surface: np.ndarray, precinct: np.ndarray | None = None,
             building: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """The ground with the surfaces painted, and how many squares of each."""
    H, W = ground.shape[:2]
    code = np.zeros((H, W), np.uint8)
    code[:min(H, surface.shape[0]), :min(W, surface.shape[1])] = surface[:H, :W]
    pave = _is(ground, (C.PALE_CONCRETE,))
    # kerbs.py's new pavement (road before): the nearest coded pavement square's surface.
    coded = pave & (code > 0)
    if coded.any():
        dist, (iy, ix) = ndimage.distance_transform_edt(~coded, return_indices=True)
        fill = pave & (code == 0) & (dist <= FILL_REACH)
        code[fill] = code[iy[fill], ix[fill]]
    out = ground.copy()
    paved = pave | _is(ground, (C.PAVING,))
    if precinct is not None:
        lawn = np.zeros((H, W), bool)
        lawn[:min(H, precinct.shape[0]), :min(W, precinct.shape[1])] = precinct[:H, :W]
        lawn &= _is(ground, GRASS)
        if building is not None:
            lawn[:min(H, building.shape[0]), :min(W, building.shape[1])] &= ~building[:H, :W].astype(bool)
        paved |= lawn
    road = _is(ground, ROAD)
    tally = {}
    for c, name, _cname, _sheet in SF.SURFACES:
        mine = (code == c) & ((road | paved) if name == "setts" else paved)
        tally[name] = int(mine.sum())
        if name != "flags":
            out[mine] = COLOUR[c]
    tally["flags"] += int((pave & (code == 0)).sum())        # nothing said: our flags, as before
    return out, tally


def main() -> int:
    map_dir = sys.argv[1]
    name = os.path.basename(os.path.normpath(map_dir))
    rs_path = os.path.join(map_dir, f"{name}_roadside.npz")
    bmp = os.path.join(map_dir, f"{name}.bmp")
    ground = np.array(Image.open(bmp).convert("RGB"))
    out = ground
    surface = None
    if not os.path.exists(rs_path):
        print(f"no {rs_path}: not a road-graph map, no pavement surfaces to paint")
    else:
        with np.load(rs_path) as rs:
            if "surface" not in rs.files:
                print(f"{rs_path} has no surface map (a hand-over from before 2026-10-29): no pavement surfaces")
            else:
                surface = rs["surface"]
                precinct = rs["precinct"] if "precinct" in rs.files else None
    if surface is not None:
        plots = os.path.join(map_dir, f"{name}_plots.npz")
        building = np.load(plots)["building"] if os.path.exists(plots) else None
        out, tally = recolour(ground, surface, precinct, building)
        print("pavement surfaces painted (squares):", tally)
    # ...then the countryside's ground: fields by crop, margins, gateway mud, tracks (country_ground.py)
    from streets import country_ground
    out, ctally = country_ground.paint_map(map_dir, out)
    ctally.pop("crops", None)
    print("countryside ground painted (squares):", ctally)
    if "--dry-run" not in sys.argv:
        Image.fromarray(out).save(bmp + ".tmp", format="BMP")
        os.replace(bmp + ".tmp", bmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
