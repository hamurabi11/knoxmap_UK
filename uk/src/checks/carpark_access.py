"""Does each laid-out car park's tarmac join a street?

On the ground Build read (<map>_ground_base.bmp): the car park's tarmac (inside its OSM
polygon), grown through any tarmac (car park, worn, carriageway), reaches carriageway
(MEDIUM_ASPHALT, the road graph's streets) or the pavement beside one (tidy.py's dropped
kerb), or not. LOG 2026-11-13 #3.

    python carpark_access.py <knoxmap map dir>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "carparks"))
sys.path.insert(0, os.path.join(HERE, ".."))
import car_parks as K  # noqa: E402
from buildings import blocks as B  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

C = K.C


def main(md):
    name = os.path.basename(os.path.normpath(md))
    info = json.load(open(os.path.join(md, f"{name}_info.json")))
    b = info["bbox"]
    proj = B.Projector.build(b["south"], b["west"], b["north"], b["east"], info["meters_per_tile"],
                             info.get("rotation") or 0.0, warp=info.get("warp"))
    g = np.array(Image.open(os.path.join(md, f"{name}_ground_base.bmp")).convert("RGB"))
    H, W = g.shape[:2]
    road = K._is(g, (C.MEDIUM_ASPHALT,))
    carriage = road | (K._is(g, (C.PALE_CONCRETE, C.PAVING)) & ndimage.binary_dilation(road, iterations=4))
    tarmac = K._is(g, (C.DARK_ASPHALT, C.DARKEST_ASPHALT, C.MEDIUM_ASPHALT)) | carriage
    lab, _ = ndimage.label(tarmac)
    street_labels = set(np.unique(lab[carriage])) - {0}
    dist = ndimage.distance_transform_edt(~carriage)
    lots = {l["osm_id"]: l for l in json.load(open(os.path.join(md, f"{name}_car_parks.json")))["lots"]}
    laid = bad = 0
    for oid, tags, poly in K.car_parks(md, info, proj):
        lot = lots.get(oid)
        if not lot or not lot.get("laid_out"):
            continue
        inside = K._raster([poly], W, H) & K._is(g, (C.DARK_ASPHALT,))
        labs = set(np.unique(lab[inside])) - {0}
        if not labs:
            continue
        laid += 1
        if labs & street_labels:
            continue
        bad += 1
        x0, y0, x1, y1 = (int(v) for v in poly.bounds)
        print(f"no road: {oid} {tags.get('name') or ''} box {[x0, y0, x1, y1]} supermarket {lot.get('supermarket')} "
              f"bays {sum(lot['bays'].values())} carriageway {dist[inside].min():.0f} squares off")
    print(f"{bad} of {laid} laid-out car parks with no tarmac way to a street")


if __name__ == "__main__":
    main(sys.argv[1])
