"""The Crop Map of England (CROME) 2024 over an area: what each field grows.

    python crome.py <area data dir> E0 N0 E1 N1        (a box in BNG metres)
    python crome.py <area data dir> --map <map dir>    (the map's box, setup_area.map_box_bng)

The Rural Payments Agency's crop map (Open Government Licence v3; SOURCES.md): England in
40 m hexagons, each with its land-use code (lucode) from satellite imagery. Fetched once
from the Environment Agency's WFS (the national layer, by the box, a page at a time) into
<area>/crome.geojson - BNG, each hex its lucode and prob - and read offline afterwards
(load). setup_area.py runs it with the area's other downloads.

What a field is drawn as (country_ground.py) comes from its hexes' majority code through
SURFACE - a lookup table, the crop as CROME says it (OSM has no crop=* here; never from
the land use round it).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request

WFS = "https://environment.data.gov.uk/spatialdata/crop-map-of-england-2024/wfs"
LAYER = "dataset-0903079b-35a2-47de-b805-77a0cc0c57bf:Crop_Map_of_England_2024"
PAGE = 5000
UA = {"User-Agent": "KnoxMap-UK crome"}
FILE = "crome.geojson"

# lucode -> the field's surface (countryside.py's field floors), from the CROME specification's
# Annex A (RPA CROME_Specification v15). Cereals stubble (rows along the field: country_ground
# picks stubble_x / _y), maize, potatoes and fallow ploughed, oilseed rape in pod (the map's
# July); grass, leys and every other crop pasture. Codes that are not a field's cover (NOT_FIELD:
# woods, water, built land, unknown) do not count towards a field's majority.
CEREALS = {"AC01", "AC18", "AC19", "AC24", "AC30", "AC32", "AC63", "AC65", "AC66", "AC68", "AC69"}
#           spring barley, millet, spring oats, spring rye, spring triticale, spring wheat,
#           winter barley, winter oats, winter wheat, winter rye, winter triticale
PLOUGHED = {"AC17", "AC44", "FA01"}                 # maize, potato, fallow land
RAPE = {"AC36", "AC67"}                             # spring oilseed, winter oilseed
NOT_FIELD = {"WO12", "WA00", "NA01", "AC00", "AB06", "TC01", "NU01", "SR01"}
SURFACE = {**{c: "stubble" for c in CEREALS}, **{c: "plough" for c in PLOUGHED}, **{c: "rape" for c in RAPE}}
DEFAULT = "pasture"                                  # PG01 grass, TG01, leys, clover, beans... and no data


def surface_of(lucode: str | None) -> str:
    """'pasture' | 'stubble' | 'plough' | 'rape' for a field's majority lucode (None: no data)."""
    return SURFACE.get((lucode or "").upper(), DEFAULT)


def fetch(area: str, box: tuple[float, float, float, float]) -> int:
    """Every hex over the box (BNG) into <area>/crome.geojson; how many."""
    feats, start = [], 0
    e0, n0, e1, n1 = box
    while True:
        q = {"service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": LAYER,
             "outputFormat": "application/json", "srsName": "EPSG:27700",
             "bbox": f"{e0},{n0},{e1},{n1},EPSG:27700", "count": PAGE, "startIndex": start}
        url = WFS + "?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
            page = json.load(r)
        got = page.get("features") or []
        for f in got:
            p = f.get("properties") or {}
            feats.append({"type": "Feature", "geometry": f["geometry"],
                          "properties": {"lucode": p.get("lucode"), "prob": p.get("prob")}})
        start += len(got)
        if len(got) < PAGE:
            break
    out = {"type": "FeatureCollection", "crs": "EPSG:27700", "source": "RPA Crop Map of England 2024 (OGL v3)",
           "box": list(box), "features": feats}
    path = os.path.join(area, FILE)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(path + ".part", path)
    return len(feats)


def load(area: str):
    """[(shapely hexagon in BNG, lucode)] from <area>/crome.geojson, or None when it is not there."""
    path = os.path.join(area, FILE)
    if not area or not os.path.exists(path):
        return None
    from shapely.geometry import shape
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [(shape(ft["geometry"]), ft["properties"].get("lucode")) for ft in data["features"]]


def majority(field, hexes, tree=None) -> str | None:
    """The lucode covering most of `field` (a shapely polygon in BNG) among its hexes that are a
    field's cover (not NOT_FIELD); None when those cover under a fifth of it."""
    from shapely.strtree import STRtree
    if not hexes or field.is_empty:
        return None
    tree = tree or STRtree([h for h, _c in hexes])
    area: dict[str, float] = {}
    for i in tree.query(field):
        h, code = hexes[int(i)]
        if not code or code in NOT_FIELD:
            continue
        a = h.intersection(field).area
        if a > 0:
            area[code] = area.get(code, 0.0) + a
    if not area or sum(area.values()) < 0.2 * field.area:
        return None
    return max(area, key=area.get)


def main() -> int:
    area = sys.argv[1]
    if "--map" in sys.argv:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import ukpaths
        sys.path.insert(0, ukpaths.KNOX)
        from area.setup_area import map_box_bng
        box = map_box_bng(sys.argv[sys.argv.index("--map") + 1])
    else:
        box = tuple(float(v) for v in sys.argv[2:6])
    n = fetch(area, box)
    print(f"CROME 2024: {n} hexes over {box} -> {os.path.join(area, FILE)}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
