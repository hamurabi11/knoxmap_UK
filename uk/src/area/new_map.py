"""A new KnoxMap map for an area, from a script (what the app's Generate does).

    python new_map.py <name> S W N E [--settings <settings.json>] [--rotate DEG | --warp <warp.json>]
                      [--widths <area data dir>] [--shape <outline.geojson>] [--download-only] [--straight-roads -1..5]
                      [--osm-from <an earlier download>] [--mpt 2.0]
    python new_map.py <name> --from-map <source map> [--straight-roads -1..5]

Run from Knoxmap/ with its environment. Into Knoxmap/output/<name>: the OSM
download for the box at any turn (renderer.cover_bbox, fetched in Overpass
tiles, cached as <name>_turned_osm.json.gz), then - with --widths - the
streets given their real widths (streets/street_widths.py, before the render),
then the map rendered at 1 m a tile, turned by --rotate or, by default, by the
streets' main direction (renderer.dominant_road_angle, as `align_streets`).
Settings from --settings (default: the Odiham source map's, else KnoxMap's own), saved beside it.
With --shape, the map is cut to a drawn outline as the app's polygon does
(rendering/shape.py: outside goes to grass; water and main roads stay).
--warp: the land warped so each settlement lies square at its own turn (no --rotate;
checks/settlement_frames.py writes the file, from this map rendered north-up first); the
map is cut to the box unless --shape is given. A warp naming cells (area/cut_maps.py) gives
the map its rectangle from a region's grid.
--osm-from: the OSM from an earlier download that covers the map (another map's
<name>_turned_osm.json.gz, a region's), not Overpass.
--mpt: metres of real ground a tile (default 1; --from-map takes the source map's). Above 1 the
roads keep real tile widths rather than shrinking with the land (ROAD_TILES), and --widths is
not applied (its widths are metres). A warp marked "frame" (a plain change of map grid, as
Arran's onto the height grid) is carried by --from-map too.
The pipeline's step 2 (Building_types/README.md); then blocks.py on.

--straight-roads: KnoxMap's own roads (Settings.straight_roads: 0 as mapped, 1
straight runs and 45-degree diagonals, 4 those cleaned, 5 upstream's Vanilla 45 degree grid, -1 square
where the buildings are (octilinear.GRID_BUILT_MODE); 2 and 3 routed) in place
of the settings file's. --from-map: the same map again under a new name (the
source map's box, turn, settings and OSM download, copied, nothing fetched) -
uk_pipeline.py's roads step when the roads are KnoxMap's rather than the road
graph's.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src: ukpaths (where KnoxMap and asset_creator are)
import ukpaths  # noqa: E402
KNOX = ukpaths.KNOX
sys.path.insert(0, KNOX)
os.chdir(KNOX)

from generator import osm, renderer  # noqa: E402
from knoxbuild.settings import Settings  # noqa: E402

OVERPASS_TILE_KM2 = 30.0                       # as app.py
# Carriageway in tiles on a map of more than 1 m a tile: a car and a player are the same size
# whatever the land's scale, so a road is drawn at its width in the game, not halved.
ROAD_TILES = {"motorway": 12, "trunk": 9, "primary": 9, "secondary": 8, "tertiary": 7, "unclassified": 6,
              "residential": 6, "living_street": 5, "service": 4, "track": 3, "bridleway": 2, "cycleway": 2,
              "footway": 2, "path": 2, "steps": 2, "pedestrian": 5}


def real_tile_widths(features, mpt: float) -> int:
    """Each highway's width tag set to its ROAD_TILES, in the metres the renderer divides by mpt."""
    n = 0
    for f in features:
        tiles = ROAD_TILES.get((f.tags.get("highway") or "").removesuffix("_link"))
        if tiles:
            f.tags = {**f.tags, "width": str(tiles * mpt)}
            n += 1
    return n


def historic_kinds(features) -> int:
    """A building mapped building=yes + historic=castle (or fort, manor, palace) keeps that kind:
    the renderer's export drops `historic`, and Brodick Castle was cut into six terraced houses."""
    n = 0
    for f in features:
        kind = f.tags.get("historic")
        if f.tags.get("building") == "yes" and kind in ("castle", "fort", "fortress", "manor", "palace"):
            f.tags = {**f.tags, "building": kind}
            n += 1
    return n


def source_scale(src: str) -> tuple[float, dict | None]:
    """The source map's metres a tile, and its warp if that is a plain frame."""
    info = json.load(open(os.path.join("output", src, f"{src}_info.json"), encoding="utf-8"))
    warp = info.get("warp")
    return float(info.get("meters_per_tile") or 1.0), warp if warp and warp.get("frame") else None


def from_map(name: str, src: str) -> tuple[list[float], float, str]:
    """The source map's box and turn; its OSM download (and the one before the street
    widths) copied in under this map's name. Returns (box, rotation, its settings file)."""
    sdir = os.path.join("output", src)
    info = json.load(open(os.path.join(sdir, f"{src}_info.json"), encoding="utf-8"))
    b = info["bbox"]
    out = os.path.join("output", name)
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(sdir, info["osm_cache"])
    for suffix in ("", ".orig"):
        if os.path.exists(cache + suffix):
            shutil.copy(cache + suffix, osm.cache_path(out, f"{name}_turned") + suffix)
    box = [b["south"], b["west"], b["north"], b["east"]]
    return box, float(info.get("rotation") or 0.0), os.path.join(sdir, "settings.json")


def from_download(path, fetch_box, shape_path=None):
    """The features of an earlier download (another map's, or a region's) that touch fetch_box,
    if it covers what the map needs - its --shape's bounds, else the whole fetch_box - and was
    made with the current filters; else None (download)."""
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        got = json.load(fh).get("bbox")
    feats = osm.load_cache(path, tuple(got)) if got else None
    if feats is None:
        print(f"--osm-from {path}: not usable (an older filter list)")
        return None
    need = fetch_box
    if shape_path:
        ring = json.load(open(shape_path, encoding="utf-8"))
        ring = ring.get("geometry", ring)["coordinates"][0]
        lons, lats = zip(*ring)
        need = (min(lats), min(lons), max(lats), max(lons))
    if not (got[0] <= need[0] and got[1] <= need[1] and got[2] >= need[2] and got[3] >= need[3]):
        print(f"--osm-from {path}: covers {got}, not {tuple(round(v, 5) for v in need)}")
        return None
    s, w, n, e = fetch_box

    def pts(g):
        for v in g:
            if isinstance(v, (list, tuple)) and v and isinstance(v[0], (int, float)):
                yield v
            elif isinstance(v, (list, tuple)):
                yield from pts(v)

    return [f for f in feats if any(s <= la <= n and w <= lo <= e for la, lo in pts(f.geometry))]


def main() -> int:
    name = sys.argv[1]
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None  # noqa: E731
    mpt, frame = float(arg("--mpt") or 1.0), None
    if arg("--from-map"):
        mpt, frame = source_scale(arg("--from-map"))
        (south, west, north, east), turned, src_settings = from_map(name, arg("--from-map"))
        if "--rotate" not in sys.argv:
            sys.argv += ["--rotate", str(turned)]
        if "--settings" not in sys.argv:
            sys.argv += ["--settings", src_settings]
    else:
        south, west, north, east = (float(v) for v in sys.argv[2:6])
    settings_path = arg("--settings") or os.path.join(KNOX, "output", "Odiham_town", "settings.json")
    out = os.path.join("output", name)
    os.makedirs(out, exist_ok=True)
    # KnoxMap's own defaults where there is no Odiham map to copy (a fresh checkout of the fork)
    raw = json.load(open(settings_path, encoding="utf-8")) if os.path.exists(settings_path) else Settings().to_dict()
    raw["align_streets"], raw["rotate_degrees"] = 0, 0.0
    if arg("--straight-roads") is not None:
        raw["straight_roads"] = int(arg("--straight-roads"))
    json.dump(raw, open(os.path.join(out, "settings.json"), "w", encoding="utf-8"), indent=2)
    settings = Settings.from_dict(raw)
    fetch_box = renderer.cover_bbox(south, west, north, east, mpt)
    cache = osm.cache_path(out, f"{name}_turned")
    features = osm.load_cache(cache, fetch_box)
    if features is None and arg("--osm-from"):
        features = from_download(arg("--osm-from"), fetch_box, arg("--shape"))
        if features is not None:
            print(f"OSM from {arg('--osm-from')}: {len(features)} features")
            osm.save_cache(cache, fetch_box, features)
    if features is None:
        print("downloading OSM for", fetch_box)
        features = osm.fetch_features_tiled(*fetch_box, max_tile_km2=OVERPASS_TILE_KM2)
        osm.save_cache(cache, fetch_box, features)
    if "--download-only" in sys.argv:          # setup_area.py: features.py reads the download before the render
        print(f"{name}: OSM download only, {len(features)} features")
        return 0
    if arg("--widths") and mpt == 1.0:
        subprocess.run([sys.executable, os.path.join(HERE, "..", "streets", "street_widths.py"), cache, arg("--widths")],
                       check=True)
        features = osm.load_cache(cache, fetch_box)
    if mpt > 1.0:
        print(f"{real_tile_widths(features, mpt)} ways at real tile widths ({mpt:g} m a tile)")
        print(f"{historic_kinds(features)} historic buildings keep their kind")
        os.environ["KNOXMAP_UK_FIELDS"] = "1"  # a field is its OSM polygon, as handover.generate has it
    warp = json.load(open(arg("--warp"), encoding="utf-8")) if arg("--warp") else frame
    if warp is not None:
        rotation = 0.0                         # the warp holds every settlement's turn
    elif arg("--rotate") is not None:
        rotation = float(arg("--rotate"))
    else:
        angle, strength = renderer.dominant_road_angle(features, south, west, north, east)
        rotation = -angle if strength >= renderer.ALIGN_MIN_STRENGTH and abs(angle) >= 0.5 else 0.0
    shape = None
    if arg("--shape"):                         # a drawn outline (GeoJSON Polygon, lon/lat), as the app's
        shape = json.load(open(arg("--shape"), encoding="utf-8"))
        shape = shape.get("geometry", shape)
    elif warp is not None:
        # a warped map's rectangle reaches past the box (its edges bend): cut to the box, where
        # the area's data is
        shape = {"type": "Polygon", "coordinates": [[[west, south], [east, south], [east, north], [west, north],
                                                     [west, south]]]}
    print(f"rendering {name}: {len(features)} features, rotation {rotation:.1f}")
    result = renderer.render(features, south, west, north, east, meters_per_tile=mpt, output_dir=out, map_name=name,
                             spawn_density=settings.spawn_density, tree_density=settings.tree_density,
                             rotation=rotation, osm_cache=os.path.basename(cache), osm_bbox=fetch_box,
                             shape=shape, straight_roads=int(settings.straight_roads), warp=warp)   # as Generate
    raw["rotate_degrees"] = rotation
    json.dump(raw, open(os.path.join(out, "settings.json"), "w", encoding="utf-8"), indent=2)
    print(f"{name}: {result.width} x {result.height} tiles, {result.cells_x} x {result.cells_y} cells")
    for stale in (f"{name}_buildings.orig.geojson", f"{name}_fences.orig.geojson"):
        if os.path.exists(os.path.join(out, stale)):
            os.remove(os.path.join(out, stale))
    return 0


if __name__ == "__main__":
    sys.exit(main())
