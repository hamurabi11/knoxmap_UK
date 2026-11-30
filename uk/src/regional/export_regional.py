"""Write KnoxMap's regional.json for a map from the building-type data.

    python export_regional.py <area data dir> <palette.json> <knoxmap map dir>

Per building (by OSM id):
  style   from its look (subtypes.py: its sub-type as in 1993) via the palette's
          subtype_styles, else its type via type_styles; listed buildings and
          unlisted High Street buildings (shops included) from their own lists.
          Where a list has several styles, the OSM id picks one, so neighbours
          differ and a rebuild picks the same.
  levels  LiDAR storeys, where the LiDAR saw the building; else the median of
          the buildings round it, at most GUESS_MAX_LEVELS (not churches,
          schools, or a building whose OSM tags give its storeys).
Buildings blocks.py drew from the LiDAR (source=lidar) take the style most of
their typed neighbours have.
  upper_wall, door_surround, bay, door  a house's parts from its style (house_parts):
          its upper floors' wall, its front door's porch, the bays in front of
          its street windows, its front door.
  style   (again) a house whose style is one of the palette's colour_sets takes
          the member for its place in its row (house_colours), so the houses of a
          painted terrace differ in colour, neighbour from neighbour; `render`
          the colours of a joined row Build draws as one building.
"""
import csv
import json
from collections import Counter
import os
import sys
import zlib

NO_LIDAR = {"", "no_building", "too_small"}
LISTED_LOOKS = {"vern_flint", "vern_thatched", "vern_timber", "vern_brick", "georgian_townhouse", "georgian_house",
                "town_cottage"}  # a listed building keeps these looks' styles
NEIGHBOURS = 6        # a LiDAR-drawn building takes the style of this many typed neighbours
NEIGHBOUR_M = 80      # ...within this far
GUESS_NEIGHBOURS = 8  # a building with no storeys of its own takes the median of this many near it
GUESS_MAX_LEVELS = 3  # ...at most this many (Odiham's tallest homes)
GUESS_DEFAULT = 2     # ...or this many with none near
CLIMBERS = ("wisteria", "ivy", "virginia", "rose")
CLIMBER_FRONT_SETBACK_M = 1.5   # a climber on the street front only where the house is this far back (none on the pavement)
BAY_SETBACK_M = 2.0   # a bay stands in front of the wall: only where the house is this far back from the road


def look_rule(rules, r):
    """The palette's `look_rules`: the first rule a types.csv row meets
    gives its styles - a lookup on the row's own evidence, never a landuse zone. A rule's keys: `look`
    (the row's look or sub-type, one of a list), `era` (one of a list), `epc_type` (one of a list),
    `min_homes` (its addresses, uprn_count, at least), `styles`; keys starting "_" are notes. None
    where no rule meets it. (Alton: purpose-built pre-1930 blocks of flats - Flat certificates, 6+
    homes - take uk_flats_edwardian.)"""
    look = r.get("look") or r.get("subtype") or ""
    for rule in rules or ():
        if "look" in rule and look not in rule["look"]:
            continue
        if "era" in rule and (r.get("era") or "") not in rule["era"]:
            continue
        if "epc_type" in rule and (r.get("epc_type") or "") not in rule["epc_type"]:
            continue
        try:
            homes = int(float(r.get("uprn_count") or 0))
        except ValueError:
            homes = 0
        if homes < rule.get("min_homes", 0):
            continue
        return rule["styles"]
    return None


def pick(options, osm_id):
    return options[int(osm_id) % len(options)] if options else None


def wall_details(oid: str, e: dict, s: dict, setback: dict, form: dict) -> list:
    """A house's window heads, cills and climber from its palette style (wall details,
    2026-11-16; knoxbuild regional_uk._wall_details): `window_heads` (a kind, or {form: kind,
    "default": kind} - a detached Victorian villa's stone lintels), `window_heads_upper` (over
    the style's upper wall: none unless named), `cills`, and `climbers` (the share of the
    style's houses with one, or {"share": f, "kinds": [...]}): the climber and its kind by a
    hash of the id, so a street varies and a rebuild gives the same; on the street front only
    where the house stands CLIMBER_FRONT_SETBACK_M back. Never over what the listed step chose.
    The keys it set."""
    got = []
    heads = s.get("window_heads")
    if isinstance(heads, dict):
        heads = heads.get(form.get(oid) or "", heads.get("default"))
    if heads and "window_heads" not in e:
        e["window_heads"] = heads
        got.append("window_heads")
        if s.get("upper_wall"):
            e["window_heads_upper"] = s.get("window_heads_upper", "none")
    if s.get("cills") and "cills" not in e:
        e["cills"] = s["cills"]
        got.append("cills")
    c = s.get("climbers")
    if c and "climbers" not in e:
        share, kinds = (c.get("share", 0), c.get("kinds") or CLIMBERS) if isinstance(c, dict) else (float(c), CLIMBERS)
        h = zlib.crc32(("climbers:" + oid).encode())
        if (h % 1000) / 1000 < share:
            e["climbers"] = {"kind": kinds[(h // 1000) % len(kinds)],
                             "front": setback.get(oid, 0) >= CLIMBER_FRONT_SETBACK_M}
            got.append("climbers")
    return got


PORCH_SETBACK_M = 7.0   # a porch stands in front of the door: the house this far back from the street's middle


def _detail_b_draw(oid: str, salt: str) -> float:
    return (zlib.crc32(f"{salt}:{oid}".encode()) % 10000) / 10000


def _detail_b_pick(shares: dict, u: float):
    acc = 0.0
    for name, share in shares.items():
        acc += share
        if u < acc:
            return name
    return None


def _detail_b_parts(oid: str, e: dict, s: dict, setback: dict, n) -> None:
    """Bargeboards, a porch in place of the style's, the Edwardian pent roof and a conservatory
    from the style's `bargeboards`, `porch_alt`, `pent` and `conservatory` (KnoxMap UK detail
    batch B), each house drawn by a hash of its id, never over what the listed step chose."""
    if s.get("bargeboards") and "bargeboards" not in e:
        e["bargeboards"] = s["bargeboards"]
        n["bargeboards"] += 1
    alt = s.get("porch_alt") or {}
    if alt and e.get("door_surround") == s.get("porch") and setback.get(oid, 0) >= PORCH_SETBACK_M:
        name = _detail_b_pick(alt, _detail_b_draw(oid, "porch"))
        if name:
            e["porch_narrow"], e["door_surround"] = e.get("door_surround"), name
            n["porch_alt"] += 1
    if (s.get("pent") and e.get("bay") and e.get("door_surround") == s.get("porch") and "pent" not in e
            and _detail_b_draw(oid, "pent") < s["pent"]):
        e["pent"] = "slate" if "slate" in str(s.get("roof_sheet", "")) else "tile"
        n["pent"] += 1
    cons = s.get("conservatory") or {}
    if cons and "conservatory" not in e:
        kind = _detail_b_pick(cons, _detail_b_draw(oid, "conservatory"))
        if kind:
            e["conservatory"] = kind
            n["conservatory"] += 1


# KnoxMap UK ED34 (2026-11-16): quoins, wall plaques and doorsteps (house_parts)
ED34_MILK_SHARE = 0.12   # milk on the step: this share of homes whose style has a front door


def _ed34_draw(oid: str, salt: str) -> float:
    return (zlib.crc32(f"{salt}:{oid}".encode()) % 10000) / 10000


def _ed34_pick(shares, u: float):
    if isinstance(shares, str):
        return shares
    acc = 0.0
    for name, share in (shares or {}).items():
        acc += share
        if u < acc:
            return name
    return None


def _ed34_parts(oid: str, e: dict, s: dict, n) -> None:
    """Quoins, a wall plaque and the front door's doorstep (KnoxMap UK ED34) from the style's
    `quoins` {kind: share}, `plaques` {kind: share}, `door_steps`, `tiled_path` {colourway: share},
    `boot_scraper`, `carriage_lamps`, `milk_bottles` (shares), each house drawn by a hash of its id,
    never over what the listed step chose."""
    if s.get("quoins") and "quoins" not in e and (q := _ed34_pick(s["quoins"], _ed34_draw(oid, "quoins"))):
        e["quoins"] = q
        n["quoins"] += 1
    if s.get("plaques") and "plaque" not in e and (p := _ed34_pick(s["plaques"], _ed34_draw(oid, "plaque"))):
        e["plaque"] = p
        n["plaque"] += 1
    if "doorstep" in e:
        return
    d = {}
    if s.get("door_steps"):
        d["steps"] = s["door_steps"]
    if s.get("tiled_path") and (c := _ed34_pick(s["tiled_path"], _ed34_draw(oid, "path"))):
        d["path"] = c
    for key, field, default in (("scraper", "boot_scraper", 0), ("lamps", "carriage_lamps", 0),
                                ("milk", "milk_bottles", ED34_MILK_SHARE if s.get("front_door") else 0)):
        if _ed34_draw(oid, key) < s.get(field, default):
            d[key] = True
    if d:
        e["doorstep"] = d
        n["doorstep"] += 1


def _ed2_parts(oid: str, e: dict, s: dict, row: str, n) -> None:
    """Crested ridges, chimney pots, eaves courses and gable panels from the style's
    `ridge_crest`, `chimney_pots`, `eaves_course` and `gable_panel` (KnoxMap UK external details
    batch ED2), never over what the listed step chose. The crest, the course and the panel are
    drawn by a hash of the house's row (`row`: the building a unit was split from), so a terrace
    keeps one look; the pots' colour by the house's own id."""
    for key, salt in (("ridge_crest", "crest"), ("eaves_course", "eaves"), ("gable_panel", "gable")):
        shares = s.get(key) or {}
        if shares and key not in e:
            kind = _detail_b_pick(shares, _detail_b_draw(row, salt))
            if kind == "dentil_white" and (e.get("wall_trim") or {}).get("cornice") != "cornice_white":
                kind = None                  # white dentils only under the white eaves cornice
            if kind:
                e[key] = kind
                n[key] += 1
    pots = s.get("chimney_pots") or {}
    if pots and "chimney_pots" not in e and s.get("chimney") is not False:
        colours = pots.get("colours") or {"red": 1.0}
        colour = _detail_b_pick(colours, _detail_b_draw(oid, "pots") * sum(colours.values())) or next(iter(colours))
        e["chimney_pots"] = {"colour": colour, "n": list(pots.get("n") or [2, 2]), "cowl": pots.get("cowl", 0.0)}
        n["chimney_pots"] += 1


# KnoxMap UK ED5 (2026-11-16): alarm boxes, meter boxes, dishes, baskets, window boxes, garage
# doors (house_parts)
ED5_FRONT_SETBACK_M = 1.5   # a basket, a window box, a meter box on the street front: the house this far back
ED5_DISH_CHIMNEY = 0.4      # dishes on a chimney (the rest on a wall): this share, where the style has stacks
ED5_SQUARIAL = 0.15         # BSB's squarial (1990) in place of a Sky dish: this share of the dishes


def _ed5_draw(oid: str, salt: str) -> float:
    return (zlib.crc32(f"{salt}:{oid}".encode()) % 10000) / 10000


def _ed5_pick(shares, u: float):
    if isinstance(shares, str):
        return shares
    acc = 0.0
    for name, share in (shares or {}).items():
        acc += share
        if u < acc:
            return name
    return None


def _ed5_parts(oid: str, e: dict, s: dict, setback: dict, n) -> None:
    """A burglar alarm box, meter boxes, a satellite dish, hanging baskets, window boxes and the
    garage's door (KnoxMap UK ED5) from the style's `alarm_box`, `meter_box`, `hanging_baskets`,
    `window_boxes`, `garage_doors` ({kind: share}), `meter_side` (the share of meter boxes on a
    side wall, not by the door), `window_boxes_upper` (on the first floor's windows too),
    `satellite` (a share; `satellite_chimney`, `squarial` shares of those), each house drawn by a
    hash of its id, never over what the listed step chose."""
    for key, field in (("alarm", "alarm_box"), ("basket", "hanging_baskets")):
        if s.get(field) and key not in e and (k := _ed5_pick(s[field], _ed5_draw(oid, key))):
            e[key] = k
            n[key] += 1
    if s.get("meter_box") and "meters" not in e and (k := _ed5_pick(s["meter_box"], _ed5_draw(oid, "meters"))):
        side = _ed5_draw(oid, "meter_side") < s.get("meter_side", 0.5)
        e["meters"] = {"kind": k, "place": "side" if side else "door"}
        n["meters"] += 1
    if s.get("window_boxes") and "window_boxes" not in e and (
            k := _ed5_pick(s["window_boxes"], _ed5_draw(oid, "window_boxes"))):
        e["window_boxes"] = {"kind": k, "upper": bool(s.get("window_boxes_upper"))}
        n["window_boxes"] += 1
    if s.get("satellite") and "satellite" not in e and _ed5_draw(oid, "dish") < s["satellite"]:
        chimney = (s.get("chimney") is not False
                   and _ed5_draw(oid, "dish_place") < s.get("satellite_chimney", ED5_DISH_CHIMNEY))
        kind = "squarial" if _ed5_draw(oid, "squarial") < s.get("squarial", ED5_SQUARIAL) else "sky"
        e["satellite"] = {"kind": kind, "place": "chimney" if chimney else "wall"}
        n["satellite"] += 1
    if any(k in e for k in ("alarm", "basket", "meters", "window_boxes", "satellite")):
        e["ed5_front"] = setback.get(oid, 0) >= ED5_FRONT_SETBACK_M
    g = e.get("garage")
    if (isinstance(g, dict) and s.get("garage_doors") and "door" not in g
            and (k := _ed5_pick(s["garage_doors"], _ed5_draw(oid, "garage_door")))):
        g["door"] = k
        n["garage_door"] += 1


def house_parts(out, pal, area, feats) -> dict:
    """Each house's parts from its palette style (user, 2026-10-19; LOG
    2026-10-19 #9, #11): `wall_trim` {"plinth": the style's `plinth`}
    (unless the listed step chose trims), `upper_wall` (a wall set for the storeys above the
    ground: [its West tile, its first window-shaped tile], on houses of two
    storeys or more), `door_surround` (the style's porch, unless the listed
    step chose one) and `bay` (where the house stands BAY_SETBACK_M or more
    back from the road: buildings.geojson `setback_m`, a unit by its parent's)
    and `garage` (to-do K09.24: the style's garage door kit; Build finds the
    flat-roofed wing beside the house that is the garage, or, where the
    style has them `integral` and the house is detached, builds one in)."""
    styles = {s["name"]: s for s in pal["palette"].get("add", [])}
    setback, form = {}, {}
    path = os.path.join(area, "buildings.geojson")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for ft in json.load(f)["features"]:
                p = ft["properties"]
                if p.get("setback_m") is not None:
                    setback[str(p.get("osm_id"))] = float(p["setback_m"])
                if p.get("form"):
                    form[str(p.get("osm_id"))] = p["form"]
    for ft in feats:
        p = ft["properties"]
        parent = str(p.get("parent_osm_id") or "")
        if parent in setback:
            setback.setdefault(str(p["osm_id"]), setback[parent])
        if parent in form:
            form.setdefault(str(p["osm_id"]), form[parent])
    # KnoxMap UK external details batch ED2: each unit's row (the building it was split from)
    row_of = {str(ft["properties"].get("osm_id")): str(ft["properties"].get("parent_osm_id")
                                                   or ft["properties"].get("osm_id")) for ft in feats}
    # (flats package) what shops.py found each building to be (a unit: its parent's)
    dwelling = {str(ft["properties"].get("osm_id")): ft["properties"].get("knox_dwelling") for ft in feats}
    for ft in feats:
        p = ft["properties"]
        if not dwelling.get(str(p.get("osm_id"))) and dwelling.get(str(p.get("parent_osm_id") or "")):
            dwelling[str(p.get("osm_id"))] = dwelling[str(p["parent_osm_id"])]
    n = Counter()
    for oid, e in out.items():
        # Downpipes on every building, not only the listed ones (user,
        # 2026-10-19; Build's drains, the listed maker's drain kit).
        if e.get("style") and not e.get("drains"):
            e["drains"] = True
            n["drains"] += 1
        s = styles.get(e.get("style"))
        if not s:
            continue
        if s.get("upper_wall") and (e.get("levels") or 1) >= 2:
            e["upper_wall"] = [f"{s['upper_wall']}_000", f"{s['upper_wall']}_016"]
            if s.get("upper_sides"):
                e["upper_sides"] = s["upper_sides"]
            n["upper_wall"] += 1
        # The style's front door (doors_uk_01, regional_uk.DOOR_STYLES; one of a
        # list by OSM id, so a terrace's doors differ), unless the listed step
        # chose one: era-right, not Build's town-wide shares (style review, 2026-11-16).
        door = s.get("front_door")
        if door and not e.get("door"):
            if isinstance(door, list):     # (by a hash of the id: split units' ids run in even steps)
                door = door[zlib.crc32(oid.encode()) % len(door)]
            e["door"] = door
            n["door"] += 1
        if s.get("porch") and not e.get("door_surround"):
            e["door_surround"] = s["porch"]
            n["porch"] += 1
        if s.get("plinth") and not e.get("wall_trim"):
            e["wall_trim"] = {"plinth": s["plinth"]}
            n["plinth"] += 1
        # The style's string course or cornice (regional_uk.TRIMS band_*/cornice_*;
        # photo review 2026-11-16: white strings on Edwardian and inter-war fronts,
        # a white eaves cornice on Georgian ones), beside its plinth, never over a
        # trim the listed step chose.
        for k, v in (s.get("wall_trim") or {}).items():
            e.setdefault("wall_trim", {}).setdefault(k, v)
            n["trim_" + k] += 1
        # The style's eaves gutters (regional_uk.gutter_kit, housing_kit/gutters.py: cast iron,
        # black or white plastic, on a fascia or not; Build round 8): by the style's period,
        # never over one the listed step chose.
        if s.get("gutter") and "gutter" not in e:
            e["gutter"] = s["gutter"]
            n["gutter"] += 1
        # SR5 (2026-11-17): the roof carried a little past the walls (timber frame, thatch:
        # regional_uk.overhang_kit), never over what the listed step chose.
        if s.get("eaves_overhang") and "eaves_overhang" not in e:
            e["eaves_overhang"] = s["eaves_overhang"]
            n["eaves_overhang"] += 1
        # The style's soil stack (drains package, 2026-11-17: regional_uk.soil_kit, housing_kit/
        # soil_stacks.py): cast iron to the 1950s, grey PVC in the 1960s-70s, black from the 1980s;
        # one a house on a back or side wall (tbx._lay_soil_stack).
        if s.get("soil_stack") and "soil_stack" not in e:
            e["soil_stack"] = s["soil_stack"]
            n["soil_stack"] += 1
        # A hipped roof where the style has them (1930s semis, council houses:
        # roof_plan's _gable hips a roof it can, steep styles excepted).
        if s.get("hip") and "hip" not in e:
            e["hip"] = True
            n["hip"] += 1
        # Wide windows in pairs on the main front where the period has them (1919-1980:
        # wider than tall; Build's tbx.py lays a pair where two window squares fit).
        if s.get("wide_windows") and "wide_windows" not in e:
            e["wide_windows"] = s["wide_windows"]
            n["wide_windows"] += 1
        # Window heads, cills and climbers by the style's period (wall_details).
        for k in wall_details(oid, e, s, setback, form):
            n[k] += 1
        if s.get("bay") and setback.get(oid, 0) >= BAY_SETBACK_M:
            e["bay"] = s["bay"]
            n["bay"] += 1
            # (SR7) the bay in the house's ground wall: the style's `bay_wall` (a wall set), else
            # the set of its `wall` (regional_uk.BAY_WALL_SHEETS; bays_uk_01 for one it lacks)
            wall = s.get("bay_wall") or (s.get("wall") or "").rsplit("_", 1)[0]
            if wall:
                e["bay_wall"] = wall
        # KnoxMap UK detail batch B (2026-11-16): bargeboards, a wider porch in place of the style's
        # (`porch_alt` {porch: share}, only PORCH_SETBACK_M or more back), the Edwardian pent roof from
        # the bay to the door (`pent`: a share) and a conservatory (`conservatory` {kind: share}), each
        # house drawn by a hash of its id, never over what the listed step chose.
        _detail_b_parts(oid, e, s, setback, n)
        # KnoxMap UK external details batch ED2 (2026-11-16): crested ridges and finials, chimney
        # pots by period, eaves courses on brick fronts, gable panels apart from the upper floor
        _ed2_parts(oid, e, s, row_of.get(oid, oid), n)
        # KnoxMap UK ED34: quoins, a wall plaque and the front door's doorstep (steps, tiled path,
        # boot scraper, carriage lamps, milk) by the style's shares, never over the listed step's
        _ed34_parts(oid, e, s, n)
        g = s.get("garage")
        if g and (e.get("levels") or 1) <= 3:
            e["garage"] = {"kit": g["kit"], "integral": bool(g.get("integral")) and form.get(oid) == "detached"}
            n["garage"] += 1
        # KnoxMap UK ED5: a burglar alarm box, meter boxes, a satellite dish, hanging baskets, window
        # boxes and the garage's door by the style's shares, never over the listed step's
        _ed5_parts(oid, e, s, setback, n)
        # Moss and lichen on an old roof (2026-11-17): the style's `roof_moss` share of its rows (a
        # terrace's houses together, by a hash of the row), never over what the listed step chose;
        # regional_uk.roof_moss_style lays the covering's mossy sheets.
        if s.get("roof_moss") and "roof_moss" not in e and _detail_b_draw(row_of.get(oid, oid), "moss") < s["roof_moss"]:
            e["roof_moss"] = True
            n["roof_moss"] += 1
        # a block of flats' balconies or Juliet guards and its door-entry panel, by the style's
        # period (its `flats` shares), a block by a hash of its row
        if s.get("flats") and dwelling.get(oid) == "flats" and (e.get("levels") or 1) >= 2 and "flats" not in e:
            e["flats"] = flats_parts(row_of.get(oid, oid), s["flats"])
            n["flats_" + (e["flats"].get("deck") or e["flats"].get("balcony") or e["flats"].get("solid")
                          or e["flats"].get("juliet") or "panel_only")] += 1
            # a flat roof where the style has one and the LiDAR reads no pitch (roof_plan.py
            # `flat_roof`; Build's own roof where there is no reading), its edge a white fascia
            if e["flats"].get("roof") == "flat" and not flats_pitched(
                    _roofs_csv(area).get(oid) or _roofs_csv(area).get(row_of.get(oid, oid))):
                e["flat_roof"] = True
                e.setdefault("wall_trim", {}).setdefault("cornice", FLATS_FASCIA)
                n["flats_flat_roof"] += 1
        # a flat-roofed block's style (1930s moderne, 1960s-70s system-built: `flat_roof`): one flat
        # roof (roof_plan.py), only on what shops.py calls flats
        if s.get("flat_roof") and dwelling.get(oid) == "flats" and "flat_roof" not in e:
            e["flat_roof"] = True
            n["flat_roof"] += 1
    return dict(n)


# An era's first year (types.csv `era`), for a row with no EPC year
ERA_YEAR = {"pre1900": 1890, "1900_1929": 1900, "1930_1949": 1930, "1950_1966": 1950, "1967_1982": 1967,
            "1983_1995": 1983, "1996_plus": 1996}


def flats_period_style(r: dict, roof: dict | None, look: str, table: dict | None) -> str | None:
    """A purpose-built block's style by the palette's `flats_by_period` rules: a lookup on its
    sub-type, era band, EPC property type, build year (types.csv epc_year, else its era's first
    year), landlord (epc_social),
    homes (uprn_count), storeys and roof shape (roofs.csv, the LiDAR's); the first rule all of
    whose keys match, else None (the sub-type's own pick stays)."""
    rules = (table or {}).get("rules") or []
    if look not in {x.get("subtype") for x in rules}:
        return None

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0
    year = int(num(r.get("epc_year"))) or ERA_YEAR.get(r.get("era") or "", 0)
    soc = r.get("epc_social")
    social = None if soc in (None, "") else num(soc) >= 0.5
    homes = int(num(r.get("uprn_count")))
    storeys = int(num((roof or {}).get("storeys_lidar")))
    shape = (roof or {}).get("roof_shape") or ""
    for x in rules:
        if x.get("subtype") != look:
            continue
        if "era" in x and (r.get("era") or "") not in x["era"]:
            continue
        if "epc_type" in x and (r.get("epc_type") or "") not in x["epc_type"]:
            continue
        if "years" in x and not (year and x["years"][0] <= year <= x["years"][1]):
            continue
        if "social" in x and social is not x["social"]:
            continue
        if "homes" in x and not x["homes"][0] <= homes <= x["homes"][1]:
            continue
        if "storeys" in x and not (storeys and x["storeys"][0] <= storeys <= x["storeys"][1]):
            continue
        if "roof" in x and shape != x["roof"]:
            continue
        return x["style"]
    return None


# A block's period details, copied as its style's `flats` has them (regional_uk.flatart_kit):
# "bay_tower" (canted / square, or {kind: share} drawn by a hash of the block), "turret", "corner"
# (drum / wrap, or {kind: share}), "stair_window". A gallery is the "deck" key with a gallery kind
# (vic_gallery, iw_gallery), drawn with the balconies.
FLATART_KEYS = ("bay_tower", "turret", "corner", "stair_window")


def flats_parts(oid: str, f: dict) -> dict:
    """A block of flats' parts from its style's `flats` {"balcony": {kind: share}, "juliet": {kind:
    share}, "panel": bool} (a lookup by period: the palette): one of the balconies or Juliet guards
    by a stable hash of the block (the shares together at most 1; the rest none), the panel by the
    communal door where the style has one (regional_uk.flats_kit; Build lays them on what it builds
    as flats only). And, where the style has them:
    - deck access ("deck") and solid-fronted balconies ("solid"), drawn with the balconies;
    - "door", "entrance", "roof", "bands", "green" copied;
    - the period details (FLATART_KEYS), each a value or {kind: share} drawn by the block's hash;
    - "walkable" (walkable balconies: regional_uk WALK_*) copied;
    - "stairs3" (real outside stairs and walkable walkways: the switch), the block's stair design
      ("stairs") drawn by its hash from "stairs" {design: share} (the rest: "inner", reached from the
      communal stair inside), the style's designs ("stairs_ok": what Build may fall back on where the
      block's own does not fit) and "deck_levels";
    - recessed balconies: "recess" (a share, or true for all) drawn by the block's hash
      (regional_uk.slab_recess_kit: a block with them has no projecting balconies), "recess_faces"
      (S, E or SE) and "canopy" (a slab's projecting roof canopy) copied, and with a recess its
      front in the block's own material ("recess_front": regional_uk.RECESS_FRONTS)."""
    u = _detail_b_draw(oid, "flats")
    out = {"balcony": None, "juliet": None, "panel": bool(f.get("panel"))}
    keys = [k for k in ("deck", "balcony", "solid", "juliet") if k in ("balcony", "juliet") or f.get(k)]
    for key in keys:
        out.setdefault(key, None)
    acc = 0.0
    for key in keys:
        for kind, share in (f.get(key) or {}).items():
            acc += share
            if u < acc and not any(out[k] for k in keys):
                out[key] = kind
    if out.get("deck") and f.get("solid"):
        out["solid"] = next(iter(f["solid"]))       # where Build finds no front for the deck
    for key in ("door", "entrance", "roof", "bands", "green"):
        if f.get(key):
            out[key] = f[key]
    for key in FLATART_KEYS:
        v = f.get(key)
        if isinstance(v, dict):                   # {kind: share}: one by the block's hash, or none
            v = _detail_b_pick(v, _detail_b_draw(oid, "flatart_" + key))
        if v:
            out[key] = v
    if f.get("walkable"):
        out["walkable"] = True
    if f.get("stairs3"):
        shares = f.get("stairs") or {}
        out["stairs3"] = True
        out["stairs"] = _detail_b_pick(shares, _detail_b_draw(oid, "stairs3")) or "inner"
        out["stairs_ok"] = list(shares)
        if f.get("deck_levels"):
            out["deck_levels"] = int(f["deck_levels"])
    share = f.get("recess")
    if share is True or (isinstance(share, (int, float)) and _detail_b_draw(oid, "flats_recess") < share):
        out["recess"] = True
    for key in ("recess_faces", "canopy"):
        if f.get(key):
            out[key] = f[key]
    if out.get("recess") and f.get("recess_front"):
        out["recess_front"] = f["recess_front"]
    return out


# A block's flat roof (the style's `flats` "roof": "flat"): wherever the
# LiDAR (roofs.csv, the block's or its row's) reads no pitch - flat, no reading, or a "complex" one
# under FLATS_COMPLEX_PITCH_DEG; a gable, hip or other pitched shape stays (Alton's real post-war
# blocks are mostly pitched: 18-44 degrees). Its edge: a white fascia (reference flats 02-03).
FLATS_PITCHED = {"gable", "hipped", "monopitch", "pyramidal", "gambrel", "mansard"}
FLATS_COMPLEX_PITCH_DEG = 15.0
FLATS_FASCIA = "cornice_white"
_ROOFS: dict = {}


def flats_pitched(roof: dict | None) -> bool:
    shape = (roof or {}).get("roof_shape") or ""
    if shape in FLATS_PITCHED:
        return True
    try:
        return shape == "complex" and float((roof or {}).get("pitch_deg") or 0) >= FLATS_COMPLEX_PITCH_DEG
    except ValueError:
        return False


def _roofs_csv(area: str) -> dict:
    if area not in _ROOFS:
        path = os.path.join(area, "roofs.csv")
        _ROOFS[area] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                _ROOFS[area] = {r["osm_id"]: r for r in csv.DictReader(f)}
    return _ROOFS[area]


def house_colours(out, pal, area, feats) -> dict:
    """A colour for each house of a painted row (palette `colour_sets`: a family of
    styles that differ only in the render's colour; Church Street, Alton, 2026-11-16).
    Runs after every step that chooses a style (and would after one that gives a
    joined row one style): a house whose style is in a set takes
    set[(crc32(row) + i) % n], i its place in its row, so neighbours differ and a
    rebuild gives the same. A row: a split building's units (by unit index, keyed by
    the parent), else a buildings.csv party-wall group (by position along the row).
    A joined row left as one building (blocks.join_rows `row_of`, no units) gets
    `render`, a colour per home in row order (Build does not read it yet: it draws
    the building in its `style`, the first). A piece takes its parent's style."""
    family = {}
    for name, members in (pal.get("colour_sets") or {}).items():
        if name.startswith("_"):
            continue
        for s in members:
            family[s] = list(members)
    if not family:
        return {}

    def colour(row, i, members):
        return members[(zlib.crc32(str(row).encode()) + i) % len(members)]

    info = {}
    path = os.path.join(area, "buildings.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("lat") and r.get("lon"):
                    info[r["osm_id"]] = (r.get("group") or "", float(r["lat"]), float(r["lon"]))

    def in_row(ids):
        """ids in order along their row: by their centres on the row's long axis."""
        import math
        pts = [(i, info[i][1] * 111320, info[i][2] * 111320 * math.cos(math.radians(info[i][1])))
               for i in ids if i in info]
        if len(pts) < 2:
            return sorted(ids)
        my, mx = sum(p[1] for p in pts) / len(pts), sum(p[2] for p in pts) / len(pts)
        syy = sum((p[1] - my) ** 2 for p in pts)
        sxx = sum((p[2] - mx) ** 2 for p in pts)
        sxy = sum((p[1] - my) * (p[2] - mx) for p in pts)
        a = 0.5 * math.atan2(2 * sxy, sxx - syy)          # the long axis (x east, y north)
        return [p[0] for p in sorted(pts, key=lambda p: ((p[2] - mx) * math.cos(a) + (p[1] - my) * math.sin(a), p[0]))]

    n = Counter()
    units, pieces, joined = {}, [], {}
    for ft in feats:
        p = ft["properties"]
        oid, parent = str(p.get("osm_id")), str(p.get("parent_osm_id") or "")
        if p.get("piece") and parent:
            pieces.append((oid, parent))
        elif parent and p.get("unit") is not None:
            units.setdefault(parent, []).append((int(p["unit"]), oid))
        elif len(p.get("row_of") or []) > 1:
            joined[oid] = [str(i) for i in p["row_of"]]
    skip = {oid for us in units.values() for _k, oid in us} | {oid for oid, _p in pieces} | set(joined)
    # split buildings: their units in order
    for parent, us in units.items():
        for i, (_k, oid) in enumerate(sorted(us)):
            members = family.get((out.get(oid) or {}).get("style"))
            if members:
                out[oid]["style"] = colour(parent, i, members)
                n["unit"] += 1
    # the rest: by party-wall group (buildings.csv), in order along the row
    groups = {}
    for oid, e in out.items():
        if oid in skip or e.get("style") not in family:
            continue
        g = info.get(oid, ("",))[0]
        groups.setdefault(g or f"own{oid}", []).append(oid)
    for g, ids in groups.items():
        for i, oid in enumerate(in_row(ids)):
            out[oid]["style"] = colour(g, i, family[out[oid]["style"]])
            n["house"] += 1
    # a joined row still one building: a colour per home
    for oid, row in joined.items():
        members = family.get((out.get(oid) or {}).get("style"))
        if members:
            out[oid]["render"] = [colour(oid, i, members) for i in range(len(row))]
            out[oid]["style"] = out[oid]["render"][0]
            n["joined_row"] += 1
    for oid, parent in pieces:
        if oid in out and parent in out and out[parent].get("style") in family:
            out[oid]["style"] = out[parent]["style"]
            n["piece"] += 1
    return dict(n)


def house_rooms(out, area, feats) -> int:
    """What Build's room solver (knoxbuild/rooms_uk.py, ROOMS.md) needs of each
    building: `rooms` {"look": its sub-type as in 1993, "form": detached /
    semi / terrace..., "epc_rooms": its EPCs' habitable rooms}. A unit takes
    its parent's."""
    path = os.path.join(area, "types.csv")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        info = {r["osm_id"]: r for r in csv.DictReader(f)}
    parent = {str(ft["properties"]["osm_id"]): str(ft["properties"].get("parent_osm_id") or "")
              for ft in feats}
    props = {str(ft["properties"]["osm_id"]): ft["properties"] for ft in feats}
    n = 0
    for oid, e in out.items():
        r = info.get(oid) or info.get(parent.get(oid, ""))
        p = props.get(oid) or props.get(parent.get(oid, "")) or {}
        # shops.py's verdict: a house, flats, homes over a shop...; and its homes (UPRNs)
        dwelling, homes = p.get("knox_dwelling"), p.get("knox_homes")
        # (a shop with no homes too: the solver lays out its ground floor and store rooms)
        # a building found in the LiDAR has no row: what is known of it is its plan and its style
        # (rooms_uk.choose_programme takes those); Build's kind decides whether it is a house
        found = p.get("source") == "lidar" and not r
        if dwelling not in ("shop_flats", "flats", "shop") and not found                 and (not r or r.get("form") in ("outbuilding", "non_residential")):
            continue
        r = r or {}
        rooms = {"look": r.get("look") or r.get("subtype") or "", "form": r.get("form") or ""}
        if dwelling:
            rooms["dwelling"] = dwelling
        if isinstance(homes, (int, float)) and homes:
            rooms["homes"] = int(homes)
        # the EPCs' rooms are each dwelling's: a building of several not cut
        # into units (flats in a house) takes none
        own = oid in info
        if str(r.get("epc_rooms") or "").isdigit() and not (own and int(r.get("uprn_count") or 1) > 1) \
                and dwelling not in ("shop_flats", "flats", "shop"):
            rooms["epc_rooms"] = int(r["epc_rooms"])
        e["rooms"] = rooms
        n += 1
    return n


def shop_trades(out) -> int:
    """Each signed shop's trade (`trade`: butcher, bank, estate_agent...), the trade its
    fascia was chosen for (names.py SIGNS), so Build lays out and stocks the shop the sign
    names (regional_uk.uses_with; ROOMS.md section 17). Runs on a finished regional.json
    too (after uk_shopfronts and uk_pubs)."""
    if not os.path.isdir(COMMERCIAL_KIT):
        return 0
    sys.path.insert(0, COMMERCIAL_KIT)
    import names as NM
    n = 0
    for e in out.values():
        sign = (e.get("fascia") or {}).get("sign")
        if sign in NM.SIGNS:
            e["trade"] = NM.SIGNS[sign][1]
            n += 1
        else:
            e.pop("trade", None)
    return n


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src: ukpaths
import ukpaths  # noqa: E402
COMMERCIAL_KIT = ukpaths.assets("commercial_kit") or ""       # none without asset_creator: no shop signs
OLD_TYPES = {"vernacular", "georgian", "victorian", "edwardian"}
OLD_ERAS = {"pre1900", "1900_1929"}
SPIFFOS_UNIT_M2 = 120      # a Spiffo's: the size of an ordinary high street unit
SPIFFOS_MAX_M2 = 180       # ...and no bigger than this (a parade of 238 m2 read as one long Spiffo's)
SUPERSTORE_M2 = 600        # a supermarket this big with no homes over it: a superstore (commercial_kit step 2)
SUPERSTORE_STYLES = ("uk_superstore_brick", "uk_superstore_buff")


def outline_m2(ft) -> float:
    """A building's real footprint in m2, from its lon/lat ring."""
    import math
    ring = ft["geometry"]["coordinates"][0] if ft["geometry"]["type"] == "Polygon" else []
    if not ring:
        return 0.0
    k = 111320 * math.cos(math.radians(ring[0][1]))
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:]))) / 2 * k * 111320


UNIT_M2 = (150, 5000)       # a works this big (no home, no shop): an industrial unit (commercial_kit step 3)
UNIT_STYLES = ("uk_unit_juniper", "uk_unit_grey")
UNIT_FLAT_TAGS = {"industrial", "warehouse", "manufacture", "factory", "storage"}
UNIT_SKIP_TAGS = {"farm_auxiliary", "barn", "farm", "cowshed", "stable", "greenhouse", "church", "school",
                  "garage", "garages", "shed", "hut", "roof", "carport", "construction", "ruins"}


def _building(p) -> str:
    """The id a look is chosen by: a piece's parent's (its pieces are one building, cut so
    the lots do not overlap: one look, one door), else the outline's own."""
    return str(p["parent_osm_id"]) if p.get("piece") and p.get("parent_osm_id") else str(p.get("osm_id"))


def _biggest(feats, want) -> dict:
    """building -> the id of its biggest outline among feats that `want` (a door goes on it)."""
    best = {}
    for ft in feats:
        p = ft["properties"]
        if want(p):
            b, m2 = _building(p), outline_m2(ft)
            if m2 > best.get(b, (0, None))[0]:
                best[b] = (m2, str(p.get("osm_id")))
    return {b: oid for b, (_m, oid) in best.items()}


def _listed(rows, p) -> bool:
    """Listed by its row (types.csv: listed_grade), its own or its parent outline's: the
    listed maker designs it (`listed` is only written by its apply.py, after this step)."""
    oid = str(p.get("osm_id"))
    return bool((rows.get(str(p.get("parent_osm_id") or oid)) or rows.get(oid) or {}).get("listed_grade"))


def uk_units(out, rows, feats) -> dict:
    """Industrial units (asset_creator/commercial_kit/industrial.py, PLAN step 3): a works
    (shops.py: no home, no shop) of UNIT_M2, not listed, not pre-1930, not a farm
    building, takes a unit style (UNIT_STYLES: profiled cladding over a brick dado), no
    windows above its ground floor (`blank_upper`) and a roller shutter on its front
    (`loading`: the style's kit; Build regional_uk.loading_for) - all only where Build's
    kind for it is industrial (regional_uk.style_for: a school's buildings are works
    here too) - and, where OSM tags it industrial or a warehouse, one flat roof."""
    import hashlib
    n = Counter()
    for ft in feats:
        p = ft["properties"]
        if p.get("knox_dwelling") != "works" or (p.get("building") or "") in UNIT_SKIP_TAGS:
            continue
        oid = str(p.get("osm_id"))
        r = rows.get(str(p.get("parent_osm_id") or oid)) or rows.get(oid) or {}
        if r.get("listed_grade") or r.get("era") in OLD_ERAS or r.get("type") in OLD_TYPES:
            continue
        m2 = outline_m2(ft)
        if not UNIT_M2[0] <= m2 <= UNIT_M2[1]:
            continue
        e = out.setdefault(oid, {})
        h = int(hashlib.md5(_building(p).encode()).hexdigest()[:8], 16)
        style = UNIT_STYLES[h % len(UNIT_STYLES)]
        e.update(style=style, blank_upper=True, loading={"kit": style[3:]})
        if p.get("building") in UNIT_FLAT_TAGS:
            e["flat_roof"] = True       # only where OSM says it is industrial (Build decides the rest)
        n[style] += 1
    return dict(n)


FARM_TAGS = {"barn", "farm_auxiliary", "cowshed", "stable"}
MODERN_ERAS = {"1950_1966", "1967_1982", "1983_1995", "1996_plus"}
FARM_SHED_M2 = 300          # a farm building of no known age this big: the modern shed
FARM_MIN_M2 = 20


def uk_farm(out, area, feats) -> dict:
    """Barns and farm buildings (asset_creator/commercial_kit/farm.py, PLAN step 4), a
    lookup: a farm-tagged building (FARM_TAGS) that is no one's home (a barn conversion
    stays a home) and not listed (the listed maker's) is the old timber barn when its
    age (types.csv era / type, outbuildings too) is pre-1930, the 1970s-90s shed when
    post-1950, and with no age the shed from FARM_SHED_M2 up, the barn below it. The
    barn's roof corrugated iron or still clay tile (by id), pitched (`pitched_roof`, roof_plan); no windows (`blank`); the
    barn's cart doors or the shed's sliding door on its front (`loading`, laid where
    Build builds a barn)."""
    import hashlib
    ages = {}
    with open(os.path.join(area, "types.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ages[r["osm_id"]] = r
    def farm(p):
        return (p.get("building") or "") in FARM_TAGS and p.get("knox_dwelling") not in ("house", "flats")
    # a building's size over all its pieces (a 400 m2 barn cut in two is still the shed)
    size = Counter()
    for ft in feats:
        if farm(ft["properties"]):
            size[_building(ft["properties"])] += outline_m2(ft)
    doors = _biggest(feats, farm)
    n = Counter()
    for ft in feats:
        p = ft["properties"]
        if not farm(p):
            continue
        oid, b = str(p.get("osm_id")), _building(p)
        r = ages.get(str(p.get("parent_osm_id") or oid)) or ages.get(oid) or {}
        if r.get("listed_grade") or size[b] < FARM_MIN_M2:
            continue
        e = out.setdefault(oid, {})
        if r.get("era") in OLD_ERAS or r.get("type") in OLD_TYPES:
            shed = False
        elif r.get("era") in MODERN_ERAS:
            shed = True
        else:
            shed = size[b] >= FARM_SHED_M2
        h = int(hashlib.md5(b.encode()).hexdigest()[:8], 16)
        style = "uk_shed_yorkshire" if shed else ("uk_barn_black_tile" if h % 5 < 2 else "uk_barn_black_iron")
        e.update(style=style, blank=True, pitched_roof=True)
        if doors.get(b) == oid:
            e["loading"] = {"kit": "shed_yorkshire" if shed else "barn_black", "kind": "barn"}
        n[style] += 1
    return dict(n)


PUB_OLD_TYPES = OLD_TYPES | {"listed_cottage", "victorian_cottage", "victorian_terrace", "georgian_townhouse",
                             "timber_framed", "flats_old"}
PUB_ESTATE_ERAS = {"1950_1966", "1967_1982"}
# the homes round a pub of no era: an estate of these types or looks dates it 1950-1982
PUB_ESTATE_HOMES = ({"estate_60s70s", "postwar_council"}, ("e70_", "pw_"))


def pub_kind(r: dict, roof: dict, homes: list) -> str:
    """A pub's fit-out (knoxbuild/fitout_uk.py: pub_kind), by its types.csv row, its roofs.csv
    row and the rows of the homes on its development (else its street): "inn" where listed,
    built before 1930 or of an old type; "estate" where not listed, flat-roofed (the LiDAR)
    and built 1950-1982 - with no era of its own, where most of those homes are an estate of
    the 1960s-70s or post-war; else "inn"."""
    if r.get("listed_grade") or r.get("era") in OLD_ERAS or r.get("type") in PUB_OLD_TYPES:
        return "inn"
    if (roof or {}).get("roof_shape") != "flat":
        return "inn"
    if r.get("era"):
        return "estate" if r["era"] in PUB_ESTATE_ERAS else "inn"
    types, looks = PUB_ESTATE_HOMES
    estate = sum(1 for h in homes if h.get("type") in types or (h.get("look") or "").startswith(looks))
    return "estate" if homes and estate * 2 > len(homes) else "inn"


def uk_pub_kinds(out, rows, roofs, feats) -> dict:
    """Every building with a pub's point (its own tags or its knox_uses) gets `pub_kind`
    (pub_kind; Build's interior and the pub's front read it). {kind: buildings}."""
    homes_of = {}
    for r in rows.values():
        if r.get("form") not in ("outbuilding", "non_residential") and r.get("type") != "non_residential":
            for key in (("dev", r.get("dev")), ("street", r.get("street"))):
                if key[1]:
                    homes_of.setdefault(key, []).append(r)
    n = Counter()
    for ft in feats:
        p = ft["properties"]
        if not any(u.get("amenity") == "pub" for u in [p] + list(p.get("knox_uses") or [])):
            continue
        oid = str(p.get("osm_id"))
        parent = str(p.get("parent_osm_id") or oid)
        r = rows.get(parent) or rows.get(oid) or {}
        homes = homes_of.get(("dev", r.get("dev"))) or homes_of.get(("street", r.get("street"))) or []
        kind = pub_kind(r, roofs.get(parent) or roofs.get(oid), homes)
        out.setdefault(oid, {})["pub_kind"] = kind
        n[kind] += 1
    return dict(n)


def uk_pubs(out, feats) -> dict:
    """Pubs (asset_creator/commercial_kit, PLAN step 5): a building with a pub's point
    whose pub has its hanging sign (asset_creator/src/pubs.py PUBS, by its name's slug)
    gets that pub's fascia in its brewery's livery (names.py pub_<key>, fascias.py) and
    a traditional front in the brewery's paint on its shop front's units, and its biggest unit a beer garden (`beer_garden`: Build's
    beer_gardens.py stands picnic benches on the open ground behind it)."""
    built = os.path.join(COMMERCIAL_KIT, "built", "fascias.json")
    if not os.path.exists(built):
        return {}
    tiles = json.load(open(built, encoding="utf-8"))["signs"]
    sys.path.insert(0, os.path.normpath(os.path.join(COMMERCIAL_KIT, "..", "src")))
    sys.path.insert(0, COMMERCIAL_KIT)
    from pubs import slug
    import names as NM
    import shopfronts as SF
    n, biggest = Counter(), {}
    for ft in feats:
        p = ft["properties"]
        names_ = [u.get("name") for u in [p] + list(p.get("knox_uses") or []) if u.get("amenity") == "pub" and u.get("name")]
        keys = [f"pub_{slug(nm)}" for nm in names_ if f"pub_{slug(nm)}" in tiles]
        if not keys:
            continue
        oid = str(p.get("osm_id"))
        e = out.get(oid) or {}
        if e.get("uk_front"):
            e["fascia"] = {"sign": keys[0], **tiles[keys[0]]}
            # a traditional front in the brewery's paint (an aluminium shop front read as a shop)
            e["uk_front"] = SF.entry(NM.brewery_of(keys[0][4:])[5])
            n["fascias"] += 1
        parent = str(p.get("parent_osm_id") or oid)
        if p.get("knox_dwelling") not in ("house",) and outline_m2(ft) > biggest.get(parent, (0, None))[0]:
            biggest[parent] = (outline_m2(ft), oid)
    for _m2, oid in biggest.values():
        out.setdefault(oid, {})["beer_garden"] = True
        n["beer_gardens"] += 1
    return dict(n)


def uk_exchanges(out, rows, feats) -> dict:
    """Telephone exchanges (asset_creator/commercial_kit, PLAN step 5): a building named
    one, or tagged telecom=exchange / building=telephone_exchange: the 1960s GPO box -
    buff brick to a flat roof (uk_exchange_buff, `flat_roof`), on its biggest unit a
    galvanised van door on a wall the camera sees and TELEPHONE EXCHANGE in cast letters
    beside it (`loading` with `signs`, as a repair garage's)."""
    built = os.path.join(COMMERCIAL_KIT, "built", "signs.json")
    if not os.path.exists(built):
        return {}
    letters = json.load(open(built, encoding="utf-8"))["signs"].get("exchange")
    ids = set()
    for ft in feats:
        p = ft["properties"]
        tagged = [p] + list(p.get("knox_uses") or [])
        if any("telephone exchange" in (u.get("name") or "").lower() or u.get("telecom") == "exchange"
               or u.get("building") == "telephone_exchange" for u in tagged):
            ids.add(str(p.get("parent_osm_id") or p.get("osm_id")))

    def exchange(p):
        return (str(p.get("parent_osm_id") or p.get("osm_id")) in ids and not _listed(rows, p)
                and p.get("knox_dwelling") not in ("house", "flats"))   # "The Old Telephone Exchange" stays a home
    doors = {str(p_id) for p_id in _biggest(feats, exchange).values()}
    n = Counter()
    for ft in feats:
        p = ft["properties"]
        oid = str(p.get("osm_id"))
        if not exchange(p):
            continue
        e = out.setdefault(oid, {})
        for k in ("loading", "blank_upper", "upper_wall", "upper_sides", "shopfront", "uk_front", "fascia"):
            e.pop(k, None)
        e.update(style="uk_exchange_buff", flat_roof=True)
        if oid in doors and letters:
            e["loading"] = {"kit": "exchange_buff", "kind": "*", "seen": True,
                            "signs": [{"tiles": letters, "where": "after"}]}
        n["exchanges"] += 1
    return dict(n)


GARAGE_USES = (("shop", "car_repair"), ("craft", "car_repair"), ("shop", "car"), ("shop", "tyres"))


def uk_garages(out, rows, feats) -> dict:
    """Repair garages (asset_creator/commercial_kit, PLAN step 5): a building with a car
    repair, tyre or motor dealer's point in it (its own tags, its knox_uses, or its
    parent outline's: Kwik Fit's was cut into three) that is no one's home and not listed:
    plain red brick (uk_garage_brick), a cream roller shutter on a wall the camera sees
    (`loading`, any kind: Build's own for these is garage, shop or works), and beside it
    the MOT board and the chain's fascia (`signs`: signs.py, fascias.py's tiles). Its shop
    front and shop sign are dropped (a workshop's wall, not a glass front)."""
    built = os.path.join(COMMERCIAL_KIT, "built", "signs.json")
    if not os.path.exists(built):
        return {}
    sys.path.insert(0, COMMERCIAL_KIT)
    import names as NM
    mot = json.load(open(built, encoding="utf-8"))["signs"].get("mot")
    if not mot:
        return {}
    garage_ids, signed = set(), {}
    # (each unit of a cut outline carries the point: the shop unit's, then the biggest)
    for ft in sorted(feats, key=lambda f: (f["properties"].get("knox_dwelling") == "shop", outline_m2(f)), reverse=True):
        p = ft["properties"]
        parent = str(p.get("parent_osm_id") or p.get("osm_id"))
        if any(u.get(k) == v for u in [p] + list(p.get("knox_uses") or []) for k, v in GARAGE_USES):
            garage_ids.add(parent)
            if p.get("knox_dwelling") not in ("house", "flats"):
                signed.setdefault(parent, str(p.get("osm_id")))     # its signs on the unit with the point
    for ft in sorted(feats, key=outline_m2, reverse=True):      # ...else on its biggest unit
        p = ft["properties"]
        parent = str(p.get("parent_osm_id") or p.get("osm_id"))
        if parent in garage_ids and p.get("knox_dwelling") not in ("house", "flats"):
            signed.setdefault(parent, str(p.get("osm_id")))
    n = Counter()
    for ft in feats:
        p = ft["properties"]
        oid = str(p.get("osm_id"))
        if (str(p.get("parent_osm_id") or oid) not in garage_ids or p.get("knox_dwelling") in ("house", "flats")
                or _listed(rows, p)):
            continue
        e = out.setdefault(oid, {})
        fascia = e.get("fascia") if isinstance(e.get("fascia"), dict) else None
        signs = [{"tiles": mot, "where": "after"}] if signed.get(str(p.get("parent_osm_id") or oid)) == oid else []
        board = next((v for v in (fascia or {}).get("versions", []) if v["length"] <= 3), None)
        if signs and board and fascia.get("sign") in NM.CHAINS:
            signs.append({"tiles": {"W": board["W"], "N": board["N"]}, "where": "before"})
        for k in ("shopfront", "uk_front", "fascia", "flat_roof"):
            e.pop(k, None)
        e.update(style="uk_garage_brick", blank_upper=True,
                 loading={"kit": "garage_brick", "kind": "*", "seen": True, "signs": signs})
        n["garages"] += 1
        n["mot"] += bool(signs)
        n["chain"] += len(signs) > 1
    return dict(n)


# Domestic garages and lock-ups (flat-roofed garages, and now and then a long flat-roofed building
# with several garage rooms): a
# building=garage / garages that is no one's home, not a repair garage's (uk_garages) and not
# listed is an English garage, not Knoxify's industrial shed (cream clapboard, a pitched roof,
# chimney stacks, one door). A lookup:
# - roof: flat (`lockup` roof "flat": felt or fibre cement, the style's) where its LiDAR height
#   (roofs.csv) is LOCKUP_FLAT_M or less, its roof_shape flat, or there is no reading; pitched
#   only where the height says so (a gable / hipped reading over LOCKUP_FLAT_M, a "complex" one
#   over LOCKUP_COMPLEX_M on a single garage; a row of lock-ups never by a "complex" reading);
# - a row of lock-ups (`row`: Build cuts it into bays, a door each, regional_uk.lockup_layout)
#   where OSM tags it garages, or it is LOCKUP_ROW_LONG_M long or longer and LOCKUP_ROW_SHORT_M
#   deep; else one garage, one door;
# - walls by the homes round it (the nearest LOCKUP_NEAR, by their looks, LOCKUP_WALL_OF): precast
#   concrete panels on the 1950s-70s council estates, buff brick on the 1960s-80s private ones,
#   red brick elsewhere (LOCKUP_WALLS: the style, its garage-door kit, its doors' shares: mostly
#   faded galvanised steel, a few painted);
# - one storey (`levels`), no windows (`blank`), no chimney (the styles'), a white fascia under
#   a brick garage's flat roof (LOCKUP_FASCIA, `wall_trim`).
LOCKUP_TAGS = {"garage", "garages"}
LOCKUP_FLAT_M = 3.3
LOCKUP_PITCHED = {"gable", "hipped", "monopitch", "pyramidal", "gambrel", "mansard"}
LOCKUP_COMPLEX_M = 4.5             # a "complex" reading (a small roof's usual, trees and the house beside
                                   # it in the LiDAR): a single garage pitched only this tall
LOCKUP_ROW_LONG_M = 7.5            # 2.5 bays of about 3 m
LOCKUP_ROW_SHORT_M = (4.0, 7.0)
LOCKUP_NEAR = (10, 150)            # the nearest this many homes within this many metres
LOCKUP_WALL_OF = {"pw_council": "concrete", "e70_council": "concrete", "pw_system": "concrete",
                  "flats_postwar": "concrete", "e70_": "buff", "e80_": "buff", "flats_modern": "buff"}
# a flat roof's edge on a brick wall: a white fascia board (the concrete panels have their coping)
LOCKUP_FASCIA = {"red": "cornice_white", "buff": "cornice_white"}
LOCKUP_WALLS = {
    "red": ("uk_lockup_red", "brick_red_50s", {"updown_galv": 0.65, "updown_faded_green": 0.2, "": 0.15}),
    "buff": ("uk_lockup_buff", "brick_buff_70s",
             {"updown_galv": 0.65, "updown_brown": 0.15, "updown_cathedral_blue": 0.05, "": 0.15}),
    "concrete": ("uk_lockup_concrete", "concrete_panel_garage",
                 {"updown_galv": 0.65, "updown_faded_green": 0.2, "updown_faded_blue": 0.15}),
}


def outline_dims_m(ft) -> tuple:
    """A building's (long, short) sides in metres: its outline's smallest bounding rectangle."""
    import math
    ring = ft["geometry"]["coordinates"][0] if ft["geometry"]["type"] == "Polygon" else []
    if len(ring) < 3:
        return 0.0, 0.0
    k = 111320 * math.cos(math.radians(ring[0][1]))
    pts = [(x * k, y * 111320) for x, y in ring]
    best = None
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        a = math.atan2(by - ay, bx - ax)
        c, s = math.cos(a), math.sin(a)
        us = [x * c + y * s for x, y in pts]
        vs = [y * c - x * s for x, y in pts]
        du, dv = max(us) - min(us), max(vs) - min(vs)
        if best is None or du * dv < best[0]:
            best = (du * dv, max(du, dv), min(du, dv))
    return (best[1], best[2]) if best else (0.0, 0.0)


def lockup_wall(looks: list) -> str:
    """The garages' wall by the looks of the homes round them, nearest first (LOCKUP_WALL_OF:
    a look or its prefix): the commonest; a tie goes to the nearest home's."""
    def wall(look):
        look = look or ""
        return LOCKUP_WALL_OF.get(look) or next((v for k, v in LOCKUP_WALL_OF.items()
                                                 if k.endswith("_") and look.startswith(k)), "red")
    walls = [wall(lk) for lk in looks]
    if not walls:
        return "red"
    n = Counter(walls)
    top = max(n.values())
    return next(w for w in walls if n[w] == top)


def lockup_entry(btag: str, long_m: float, short_m: float, roof: dict | None, wall: str) -> dict:
    """A garage's regional.json fields (the lookup above)."""
    style, kit, doors = LOCKUP_WALLS[wall]
    try:
        height = float((roof or {}).get("height_m") or 0)
    except ValueError:
        height = 0.0
    shape = (roof or {}).get("roof_shape") or ""
    row = btag == "garages" or (long_m >= LOCKUP_ROW_LONG_M
                                and LOCKUP_ROW_SHORT_M[0] <= short_m <= LOCKUP_ROW_SHORT_M[1])
    # (a lock-up row is flat unless the LiDAR reads a pitched shape: Alton's 53 m row read "complex", 4.7 m)
    pitched = (shape in LOCKUP_PITCHED and height > LOCKUP_FLAT_M) or (
        shape == "complex" and height > LOCKUP_COMPLEX_M and not row)
    # (no downpipes: `gutter` none - review: a black pipe at every corner)
    out = {"style": style, "levels": 1, "blank": True, "gutter": "none",
           "lockup": {"kit": kit, "doors": dict(doors), "row": row, "roof": "pitched" if pitched else "flat"}}
    if not pitched and LOCKUP_FASCIA.get(wall):
        out["wall_trim"] = {"cornice": LOCKUP_FASCIA[wall]}    # the flat roof's edge: a painted fascia
    return out


# ==== council tower blocks =========================================================================
# A local-authority block of flats of TOWER_MIN_LEVELS storeys or more (the LiDAR's storeys) is a
# 1960s-70s council tower (Hampshire's: Southampton, Portsmouth, Gosport, Basingstoke), not a tall
# low-rise block: style TOWER_STYLE, its full height (regional_uk.levels_for: past the map's
# max_levels, to the game's own ceiling), and `tower` (regional_uk.tower_roof: a flat roof and the
# lift motor room on top). By the building's 1993 look (area/subtypes.py), as a lookup: post-war
# flats, flats of no known era, and the council estates' looks; never a listed building.
TOWER_STYLE = "uk_council_tower"
TOWER_MIN_LEVELS = 5
TOWER_LOOKS = {"flats_postwar", "unknown_flats"}
TOWER_LOOK_PREFIXES = ("pw_", "e70_")


def tower_entry(e: dict) -> dict:
    """The entry made a council tower (its style, full height and roof-top plant room)."""
    e["style"] = TOWER_STYLE
    e["full_height"] = True
    e["tower"] = {"plant": True}
    return e


def council_towers(out, rows, feats, pal) -> int:
    """Each block of flats (shops.py's knox_dwelling "flats"; a unit by its parent's) of a council
    look and TOWER_MIN_LEVELS storeys or more made a tower (tower_entry); how many."""
    if not any(s.get("name") == TOWER_STYLE for s in pal["palette"].get("add", [])):
        return 0
    props = {str(ft["properties"].get("osm_id")): ft["properties"] for ft in feats}
    n = 0
    for oid, e in out.items():
        p = props.get(oid, {})
        parent = str(p.get("parent_osm_id") or oid)
        dwelling = p.get("knox_dwelling") or props.get(parent, {}).get("knox_dwelling")
        r = rows.get(oid) or rows.get(parent) or {}
        look = r.get("look") or r.get("subtype") or ""
        if (dwelling == "flats" and (e.get("levels") or 0) >= TOWER_MIN_LEVELS and not r.get("listed_grade")
                and (look in TOWER_LOOKS or look.startswith(TOWER_LOOK_PREFIXES))):
            tower_entry(e)
            n += 1
    return n


# ==== council slab blocks ==========================================================================
# A 1960s council slab block: a long rectangle of flats at full height, with recessed balconies (the
# palette's `flats` "recess"). It is the point tower's machinery (tower_entry: full height, the flat
# roof, the lift motor room, lifts and stairs) in a slab style (SLAB_STYLES). Showcase only, as the
# tower: no rule gives it (the maps have no flats of TOWER_MIN_LEVELS storeys; a real slab would be
# given by its id).
SLAB_STYLES = ("uk_council_slab", "uk_council_slab_buff")
# the roof's lift motor and tank range, squares along and across the slab: long enough (Build's
# _pick_corridor: 60% of the length, on every storey) that the flats open off a corridor down the
# middle, as a real slab's, not round a stair hall as a point tower's
SLAB_PLANT = (22, 7)
# ...and its wall, where the style's own would not do: the cream band wall's dark strip read as a glazed
# penthouse on it (the art review); the photos' motor rooms are near-blank panels
SLAB_PLANT_WALL = {"uk_council_slab": ["walls_house_uk_02_panel_dark_slab_000", "walls_house_uk_02_panel_dark_slab_016"]}


def slab_entry(e: dict, style: str = SLAB_STYLES[0]) -> dict:
    """The entry made a council slab block in `style` (one of SLAB_STYLES): tower_entry's full
    height and roof-top plant room, the slab's style."""
    tower_entry(e)
    e["style"] = style if style in SLAB_STYLES else SLAB_STYLES[0]
    e["tower"] = {"plant": list(SLAB_PLANT)}
    if e["style"] in SLAB_PLANT_WALL:
        e["tower"]["plant_wall"] = list(SLAB_PLANT_WALL[e["style"]])
    return e


def uk_lockups(out, area, feats) -> dict:
    """Domestic garages and lock-ups (above): each building=garage / garages the lookup takes,
    its entry (lockup_entry, in place of anything a step before gave it). The homes round it:
    types.csv rows of homes (not outbuildings, not non-domestic) placed by buildings.csv; the
    garage by its outline's corners. {"rows" / "garages" / wall / roof: buildings}."""
    import math
    import numpy as np
    types, where, roofs = {}, {}, {}
    for fn, into in (("types.csv", types), ("roofs.csv", roofs)):
        path = os.path.join(area, fn)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                into.update({r["osm_id"]: r for r in csv.DictReader(f)})
    path = os.path.join(area, "buildings.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            where = {r["osm_id"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)
                     if r.get("lat") and r.get("lon")}
    homes = [(where[k], r.get("look") or r.get("subtype") or "") for k, r in types.items()
             if k in where and r.get("form") not in ("outbuilding", "non_residential")
             and r.get("type") not in ("outbuilding", "non_residential")]
    if homes:
        kx = 111320 * math.cos(math.radians(homes[0][0][0]))
        pts = np.array([[ll[0] * 111320, ll[1] * kx] for ll, _lk in homes])
    n = Counter()
    for ft in feats:
        p = ft["properties"]
        btag = (p.get("building") or "").strip().lower()
        if btag not in LOCKUP_TAGS or ft["geometry"]["type"] != "Polygon":
            continue
        if p.get("knox_dwelling") in ("house", "flats", "shop", "shop_flats"):
            continue
        oid = str(p.get("osm_id"))
        parent = str(p.get("parent_osm_id") or oid)
        e = out.get(oid) or {}
        if e.get("style") == "uk_garage_brick" or e.get("loading"):
            continue                    # a repair garage (uk_garages)
        if (types.get(parent) or types.get(oid) or {}).get("listed_grade"):
            continue
        looks = []
        if homes:
            ring = ft["geometry"]["coordinates"][0]
            lat = sum(c[1] for c in ring) / len(ring)
            lon = sum(c[0] for c in ring) / len(ring)
            d = np.hypot(pts[:, 0] - lat * 111320, pts[:, 1] - lon * kx)
            looks = [homes[i][1] for i in np.argsort(d)[:LOCKUP_NEAR[0]] if d[i] <= LOCKUP_NEAR[1]]
        wall = lockup_wall(looks)
        long_m, short_m = outline_dims_m(ft)
        entry = lockup_entry(btag, long_m, short_m, roofs.get(oid) or roofs.get(parent), wall)
        out[oid] = entry
        n["rows" if entry["lockup"]["row"] else "garages"] += 1
        n[wall] += 1
        n[entry["lockup"]["roof"]] += 1
    return dict(n)


CAR_PARK_REACH_M = 80      # a superstore faces the car parks within this of it


def car_park_side(ft, parks, proj) -> str | None:
    """The side of a building (game N/E/S/W) the car parks near it lie on: each park
    within CAR_PARK_REACH_M of its outline, weighted by its size over that distance, summed
    per side (the side its middle lies on from the building's, in the game's turned frame); the
    side with most.

    Outline to outline (LOG 2026-11-13): measured middle to middle, a superstore of 85 x 63 m
    had no car park within reach - Waitrose's, across the road from its door, was 90 m from its
    middle - so no front, and car_parks.py gave it no car park of its own. Per side, not one
    vector: car parks on opposite sides cancelled and left their small sideways parts to decide
    (Waitrose came out E, the railway)."""
    import math
    from shapely.geometry import Polygon
    ring = ft["geometry"]["coordinates"][0] if ft["geometry"]["type"] == "Polygon" else []
    if not ring:
        return None
    lat = sum(c[1] for c in ring) / len(ring)
    lon = sum(c[0] for c in ring) / len(ring)
    bx, by = proj.to_px(lat, lon)
    k = 111320 * math.cos(math.radians(lat))
    metres = lambda r: Polygon([((c[0] - lon) * k, (c[1] - lat) * 111320) for c in r]).buffer(0)
    me = metres(ring)
    score = {}
    for plat, plon, m2, pring in parks:
        d = me.distance(metres(pring))
        if d > CAR_PARK_REACH_M:
            continue
        px, py = proj.to_px(plat, plon)
        dx, dy = px - bx, py - by
        side = ("E" if dx > 0 else "W") if abs(dx) >= abs(dy) else ("S" if dy > 0 else "N")
        score[side] = score.get(side, 0.0) + m2 / max(d, 1.0)
    if not score:
        return None
    return max(score, key=lambda s: (score[s], s))


def _parks(map_dir):
    """Car parks of the map's areas (amenity=parking): (lat, lon, m2, ring) of each."""
    path = os.path.join(map_dir, f"{os.path.basename(os.path.normpath(map_dir))}_areas.geojson")
    if not os.path.exists(path):
        return []
    out = []
    for f in json.load(open(path, encoding="utf-8"))["features"]:
        if f["properties"].get("amenity") != "parking":
            continue
        polys = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]]
        for poly in polys:
            ring = poly[0]
            g = {"geometry": {"type": "Polygon", "coordinates": [ring]}}
            out.append((sum(c[1] for c in ring) / len(ring), sum(c[0] for c in ring) / len(ring), outline_m2(g), ring))
    # a superstore's car park deck cut out of its OSM outline (buildings/decks.py)
    bpath = os.path.join(map_dir, f"{os.path.basename(os.path.normpath(map_dir))}_buildings.geojson")
    if os.path.exists(bpath):
        for f in json.load(open(bpath, encoding="utf-8"))["features"]:
            for ring in f["properties"].get("knox_deck") or []:
                g = {"geometry": {"type": "Polygon", "coordinates": [ring]}}
                out.append((sum(c[1] for c in ring) / len(ring), sum(c[0] for c in ring) / len(ring), outline_m2(g), ring))
    return out


def _projector(map_dir):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from buildings import blocks as B
    with open(os.path.join(map_dir, f"{os.path.basename(os.path.normpath(map_dir))}_info.json"), encoding="utf-8") as f:
        info = json.load(f)
    bb = info["bbox"]
    return B.Projector.build(bb["south"], bb["west"], bb["north"], bb["east"], info["meters_per_tile"],
                             info.get("rotation") or 0.0, warp=info.get("warp"))


def uk_shopfronts(out, rows, feats, map_dir=None) -> dict:
    """Each shop's front and sign from asset_creator's commercial kit (PLAN step 1):
    `uk_front` (a finish of shopfronts_uk_01) and `fascia` (a names.SIGNS key, or
    none). The sign is names.sign_for's lookup (a chain from the shop's own name,
    else its trade's, at most one of each chain a town). The front: a traditional
    painted one on a listed or pre-1930 building unless a 1993 chain had refitted it
    (a chain's sign and not listed: aluminium), else aluminium; the paint by OSM id.
    Both are written with their tile names (shopfronts.entry, built/fascias.json).
    A supermarket of SUPERSTORE_M2 or more with no homes over it takes a superstore
    style (SUPERSTORE_STYLES: brick to the eaves - the user dropped the cladding, 2026-10-20),
    no windows above its ground floor (`blank_upper`), and its front on the side its car parks are
    (`front`, car_park_side; Build's regional_uk.front_of).
    A town whose OSM has no McDonald's gets one Spiffo's (`spiffos`: Build gives it
    the game's Spiffo's rooms, regional_uk.uses_with): its Subway, else its biggest
    takeaway, else a cafe - its front on a face the camera sees, one business, a unit of an
    ordinary size first - in the game's
    own Spiffo's front and neon (SF.SPIFFOS_FRONT)."""
    if not os.path.isdir(COMMERCIAL_KIT):
        return {}
    sys.path.insert(0, COMMERCIAL_KIT)
    import names as NM
    import shopfronts as SF
    trad = [f[0] for f in SF.FINISHES if f[1] == "trad"]
    modern = [f[0] for f in SF.FINISHES if f[1] == "modern"]
    built = os.path.join(COMMERCIAL_KIT, "built", "fascias.json")      # fascias.py's tiles for each sign
    fascia_tiles = json.load(open(built, encoding="utf-8"))["signs"] if os.path.exists(built) else {}
    big = os.path.join(COMMERCIAL_KIT, "built", "fascias_big.json")    # ...and the superstores' big signs
    big_tiles = json.load(open(big, encoding="utf-8"))["signs"] if os.path.exists(big) else {}
    taken: set = set()
    n = Counter()
    parks = proj = None
    spiffo_pool = []          # (front unseen, several businesses, too big, listed, rank, size off a unit's, osm id)
    for ft in sorted(feats, key=lambda f: str(f["properties"].get("osm_id"))):
        p = ft["properties"]
        if p.get("knox_dwelling") not in ("shop", "shop_flats"):
            continue
        oid = str(p.get("osm_id"))
        parent = str(p.get("parent_osm_id") or oid)
        r = rows.get(parent) or rows.get(oid) or {}
        sign = NM.sign_for(oid, NM.shop_tags(p), p.get("name") or "", taken)
        listed = bool(r.get("listed_grade"))
        old = listed or r.get("type") in OLD_TYPES or r.get("era") in OLD_ERAS
        chain = bool(sign) and not sign.startswith("ind_")
        h = NM._hash(oid, "front")
        finish = trad[h % len(trad)] if old and (listed or not chain) else modern[h % len(modern)]
        e = out.setdefault(oid, {})
        # the tiles themselves, inlined (as apply.py does a landmark's): Build reads nothing else
        e["uk_front"] = SF.entry(finish)
        if sign and sign in fascia_tiles:
            e["fascia"] = {"sign": sign, **fascia_tiles[sign]}
        uses = p.get("knox_uses") or []
        # A superstore: brick to its eaves (supermarket.py's kits; user, 2026-10-20: no cladding)
        if (p.get("knox_dwelling") == "shop" and any(u.get("shop") == "supermarket" for u in uses)
                and outline_m2(ft) >= SUPERSTORE_M2 and not listed):
            e["style"] = SUPERSTORE_STYLES[h % len(SUPERSTORE_STYLES)]
            e["blank_upper"] = True                     # no windows above its ground floor
            e["superstore"] = True                      # glass only round its entrance (tbx.py)
            e["flat_roof"] = True                       # one flat roof (roof_plan.py)
            # its lorry dock round the back (industrial.py's shutter in its brick; Build
            # regional_uk.loading_for: the side away from its front, never the car park's)
            e["loading"] = {"kit": e["style"][3:], "kind": "shop", "back": True}
            if sign in big_tiles:
                # its name big on the cladding, over the ordinary fascia's versions
                e["fascia"] = {"sign": sign, "plain": None,
                               "versions": big_tiles[sign] + (fascia_tiles.get(sign) or {}).get("versions", [])}
            if map_dir:
                if parks is None:
                    parks, proj = _parks(map_dir), _projector(map_dir)
                side = car_park_side(ft, parks, proj)
                if side:
                    e["front"] = side                   # a superstore faces its car park, not the road
            n["superstores"] += 1
        names = " ".join([p.get("name") or ""] + [u.get("name") or "" for u in uses]).lower()
        amen = {(u.get("amenity") or "") for u in uses}
        rank = 0 if "subway" in names else 1 if "fast_food" in amen else 2 if "cafe" in amen else None
        # not a hotel, hall or bar (no fascia), not a chain under its own name (the
        # Subway's sign is a 1993 stand-in chain's, which it may still give up)
        own_chain = any(NM.chain_of(x) for x in [p.get("name")] + [u.get("name") for u in uses])
        if rank is not None and sign and not own_chain:
            # One business in one ordinary unit, its size nearest a high street unit's
            # (Odiham's first pick was a 34-square parade of two businesses, 2026-10-20).
            m2 = outline_m2(ft)
            businesses = sum(1 for u in uses if u.get("name"))
            # its front where the game's camera sees it (south or east): on a north or
            # west wall the neon is seen from inside only (Odiham's first unit faced west)
            hidden = p.get("knox_front") not in ("S", "E")
            spiffo_pool.append((hidden, businesses > 1, m2 > SPIFFOS_MAX_M2, listed, rank,
                                abs(m2 - SPIFFOS_UNIT_M2), oid, sign))
        n["trad" if finish in trad else "modern"] += 1
        n["signed"] += bool(sign)
    # A Spiffo's, the game's own chain, in a town with no McDonald's (user,
    # 2026-10-20): its Subway (none in 1993), else its biggest takeaway or cafe.
    if "spiffos" not in taken and spiffo_pool:
        *_rank, oid, _sign = min(spiffo_pool)
        e = out[oid]
        e["spiffos"] = True
        e["uk_front"] = SF.entry("spiffos")                 # the game's own Spiffo's walls and neon
        e["fascia"] = dict(SF.SPIFFOS_FASCIA)
        n["spiffos"] = oid
    return dict(n)


def main() -> int:
    area, palette_path, map_dir = sys.argv[1:4]
    with open(palette_path, encoding="utf-8") as f:
        pal = json.load(f)
    roofs = {}
    roofs_path = os.path.join(area, "roofs.csv")
    if os.path.exists(roofs_path):
        with open(roofs_path, encoding="utf-8") as f:
            roofs = {r["osm_id"]: r for r in csv.DictReader(f)}
    def options_for(r):
        """The styles a building of this kind may take, and why."""
        named = next((s for word, s in pal.get("name_styles", {}).items()
                      if word in (r["list_name"] or "").upper()), None)
        if named:
            return [named], "name"
        # The sub-type as it stood in 1993 (area/subtypes.py), else the older type.
        look = r.get("look") or r.get("subtype")
        # A listed building's own look (flint, thatch, Georgian: from its listing)
        # is more telling than the generic listed styles (2026-11-16: uk_vern_flint,
        # _thatch and uk_georgian_grey were never reached). The listed step
        # (listed_building_maker/apply.py) still restyles those with a description.
        if r["listed_grade"] and look in LISTED_LOOKS and look in pal.get("subtype_styles", {}):
            return pal["subtype_styles"][look], look
        if r["listed_grade"]:
            return pal["listed_styles"], "listed"
        if r["street"] == "High Street":
            return pal["high_street_unlisted"], "high_street"
        ruled = look_rule(pal.get("look_rules"), r)        # (flats2) a lookup on the row's own evidence
        if ruled:
            return ruled, "rule:" + (look or "")
        if look and look in pal.get("subtype_styles", {}):
            return pal["subtype_styles"][look], look
        if r["type"] in pal["type_styles"]:
            return pal["type_styles"][r["type"]], r["type"]
        return [], "knoxmap"

    out, why, rows = {}, {}, {}
    with open(os.path.join(area, "types.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["form"] == "outbuilding":
                continue
            rows[r["osm_id"]] = r
            entry = {}
            options, reason = options_for(r)
            if options:
                # an era-unknown look: one style for its whole development (a street of them alike)
                entry["style"] = pick(options, r["dev"] if reason.startswith("unknown_") and r.get("dev") else r["osm_id"])
                # (flatstyles package) a purpose-built block's style by its period (palette flats_by_period)
                entry["style"] = flats_period_style(r, roofs.get(r["osm_id"]), reason,
                                                    pal.get("flats_by_period")) or entry["style"]
            roof = roofs.get(r["osm_id"])
            if roof and roof.get("roof_shape") not in NO_LIDAR and roof.get("storeys_lidar"):
                entry["levels"] = int(roof["storeys_lidar"])
            if entry:
                out[r["osm_id"]] = entry
                why[reason] = why.get(reason, 0) + 1

    # Units split out of a long outline (split_units.py): each takes its
    # parent's kind, but neighbours are styled apart so the row reads as
    # separate buildings. Pieces (blocks.py) keep the parent's look. Where the parent's kind allows only one style the
    # palette's unit_styles give the variety.
    name = os.path.basename(os.path.normpath(map_dir))
    gj_path = os.path.join(map_dir, f"{name}_buildings.geojson")
    units = 0
    if os.path.exists(gj_path):
        with open(gj_path, encoding="utf-8") as f:
            feats = json.load(f)["features"]
        for ft in feats:
            p = ft["properties"]
            parent = str(p.get("parent_osm_id") or "")
            if not parent or parent not in rows:
                continue
            if p.get("piece"):
                # A piece of one building, cut so the lots do not overlap
                # (blocks.py): it looks like the rest of that building.
                out[str(p["osm_id"])] = dict(out.get(parent, {}))
                units += 1
                continue
            options, reason = options_for(rows[parent])
            # A housing kit's style (by_id_only) stays: the generic unit_styles
            # took the bays, porches and plinths off every split terrace (QA, 2026-10-19).
            kit = {s["name"] for s in pal["palette"].get("add", []) if s.get("by_id_only")}
            if len(options) < 2 and not set(options) & kit:
                options = pal.get("unit_styles") or options
            entry = {k: v for k, v in out.get(parent, {}).items() if k != "style"}
            if options:
                entry["style"] = options[(int(parent) + int(p.get("unit", 0))) % len(options)]
                # (flatstyles package) a unit of a purpose-built block: its parent's period style
                entry["style"] = flats_period_style(rows[parent], roofs.get(parent), reason,
                                                    pal.get("flats_by_period")) or entry["style"]
            out[str(p["osm_id"])] = entry
            units += 1
        if units:
            why["unit"] = units
        # A row joined into one building (blocks.join_rows) carries its first
        # home's id, so it took that home's look; it takes the look most of its
        # homes share instead (2026-11-16: three Kingsmead town cottages lost
        # theirs to a first house of another kind).
        joined_rows = 0
        for ft in feats:
            p = ft["properties"]
            ids = [str(i) for i in p.get("row_of") or [] if str(i) in rows]
            oid = str(p.get("osm_id"))
            if len(ids) < 2 or oid not in rows or p.get("unit") is not None:
                continue
            looks = [rows[i].get("look") or rows[i].get("subtype") or "" for i in ids]
            top = max(set(looks), key=lambda k: (looks.count(k), -looks.index(k)))
            mine = rows[oid].get("look") or rows[oid].get("subtype") or ""
            if top == mine or looks.count(top) * 2 <= len(looks):
                continue
            options, reason = options_for(rows[ids[looks.index(top)]])
            if options:
                out.setdefault(oid, {})["style"] = pick(options, oid)
                joined_rows += 1
        if joined_rows:
            why["joined_row_majority"] = joined_rows
    # Buildings OSM lacks, drawn from the LiDAR (blocks.py): no type of their
    # own, so the style most of the typed buildings around them have - an
    # estate is built at one time, in one look.
    lidar_built = 0
    if os.path.exists(gj_path):
        import math
        with open(os.path.join(area, "buildings.csv"), encoding="utf-8") as f:
            where = {r["osm_id"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)
                     if r.get("lat") and r.get("lon")}
        typed = [(where[k], v["style"]) for k, v in out.items() if k in where and v.get("style")]
        found = [ft for ft in feats if ft["properties"].get("source") == "lidar"]
        rows_of: dict = {}                  # a row cut into homes takes one style: it was built as one
        for ft in found:
            rows_of.setdefault(str(ft["properties"].get("parent_osm_id") or ft["properties"]["osm_id"]), []).append(ft)
        for ft in found:
            p = ft["properties"]
            ring = [c for f in rows_of[str(p.get("parent_osm_id") or p["osm_id"])]
                    for c in f["geometry"]["coordinates"][0]]
            lat = sum(c[1] for c in ring) / len(ring)
            lon = sum(c[0] for c in ring) / len(ring)

            def dist(ll):
                return math.hypot((ll[0] - lat) * 111320, (ll[1] - lon) * 111320 * math.cos(math.radians(lat)))
            near = sorted(typed, key=lambda t: dist(t[0]))[:NEIGHBOURS]
            near = [st for ll, st in near if dist(ll) <= NEIGHBOUR_M]
            style = Counter(near).most_common(1)[0][0] if near else (pal.get("unit_styles") or [None])[0]
            if style:
                out[str(p["osm_id"])] = {"style": style}
                lidar_built += 1
        if lidar_built:
            why["lidar"] = lidar_built
    # A shop's front (shops.py: knox_dwelling): a painted storefront in one of
    # the palette's heritage colours, picked by OSM id like the wall styles,
    # and a unit by its parent and place in the row, so the shops of a row
    # differ. Build uses it where it draws Erika's storefronts.
    shopfronts = 0
    if os.path.exists(gj_path) and pal.get("shopfronts"):
        for ft in feats:
            p = ft["properties"]
            if p.get("knox_dwelling") not in ("shop", "shop_flats"):
                continue
            parent = str(p.get("parent_osm_id") or p.get("osm_id"))
            if not parent.isdigit():
                continue
            key = int(parent) + int(p.get("unit") or 0)
            out.setdefault(str(p["osm_id"]), {})["shopfront"] = pal["shopfronts"][key % len(pal["shopfronts"])]
            shopfronts += 1
    uk_fronts = uk_shopfronts(out, rows, feats, map_dir) if os.path.exists(gj_path) else {}
    units_made = uk_units(out, rows, feats) if os.path.exists(gj_path) else {}
    farm_made = uk_farm(out, area, feats) if os.path.exists(gj_path) else {}
    garages_made = uk_garages(out, rows, feats) if os.path.exists(gj_path) else {}
    lockups_made = uk_lockups(out, area, feats) if os.path.exists(gj_path) else {}     # (garages package)
    pubs_made = uk_pubs(out, feats) if os.path.exists(gj_path) else {}
    pub_kinds = uk_pub_kinds(out, rows, roofs, feats) if os.path.exists(gj_path) else {}
    exchanges_made = uk_exchanges(out, rows, feats) if os.path.exists(gj_path) else {}
    trades_made = shop_trades(out)
    # A building the LiDAR did not see (built since 2019, or outside the
    # area's data) had no storeys of its own, and Build guessed: an untagged
    # 190 m2 building became five storeys of flats in a two-storey town. It
    # takes the storeys of the buildings round it instead (the median of the
    # nearest GUESS_NEIGHBOURS within NEIGHBOUR_M, at most GUESS_MAX_LEVELS;
    # GUESS_DEFAULT with none near). Churches and schools are left to the
    # roof planner and Build.
    guessed = 0
    if os.path.exists(gj_path):
        import math
        import numpy as np

        def centre(ft):
            ring = ft["geometry"]["coordinates"][0]
            return (sum(c[1] for c in ring) / len(ring), sum(c[0] for c in ring) / len(ring))
        known = [(centre(ft), out[str(ft["properties"].get("osm_id"))]["levels"]) for ft in feats
                 if ft["geometry"]["type"] == "Polygon" and "levels" in out.get(str(ft["properties"].get("osm_id")), {})]
        if known:
            pts = np.array([[ll[0] * 111320, ll[1] * 111320 * math.cos(math.radians(ll[0]))] for ll, _l in known])
            lv = np.array([lvl for _ll, lvl in known])
        for ft in feats:
            p = ft["properties"]
            oid = str(p.get("osm_id"))
            if ft["geometry"]["type"] != "Polygon" or "levels" in out.get(oid, {}) or p.get("building:levels"):
                continue
            if (p.get("amenity") or "") in ("place_of_worship", "school") or \
                    (p.get("building") or "") in ("church", "chapel", "cathedral", "school"):
                continue
            levels = GUESS_DEFAULT
            if known:
                lat, lon = centre(ft)
                d = np.hypot(pts[:, 0] - lat * 111320, pts[:, 1] - lon * 111320 * math.cos(math.radians(lat)))
                near = np.argsort(d)[:GUESS_NEIGHBOURS]
                near = near[d[near] <= NEIGHBOUR_M]
                if len(near):
                    levels = int(round(float(np.median(lv[near]))))
            out.setdefault(oid, {})["levels"] = max(1, min(GUESS_MAX_LEVELS, levels))
            guessed += 1
    # Arches: the squares where a road or path passes through a building
    # (passages.py), left out of its ground floor by Build.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import passages as P
    from buildings import blocks as B
    with open(os.path.join(map_dir, f"{os.path.basename(os.path.normpath(map_dir))}_info.json"), encoding="utf-8") as f:
        info = json.load(f)
    bb = info["bbox"]
    proj = B.Projector.build(bb["south"], bb["west"], bb["north"], bb["east"], info["meters_per_tile"],
                             info.get("rotation") or 0.0, warp=info.get("warp"))
    arches = P.passages(map_dir, info, proj)
    for oid, cells in arches.items():
        out.setdefault(oid, {})["passage"] = cells
    why["council_tower"] = council_towers(out, rows, feats if os.path.exists(gj_path) else [], pal)   # (tower package)
    colours = house_colours(out, pal, area, feats if os.path.exists(gj_path) else [])
    parts = house_parts(out, pal, area, feats if os.path.exists(gj_path) else [])
    parts["rooms"] = house_rooms(out, area, feats if os.path.exists(gj_path) else [])
    regional = {"palette": pal["palette"], "buildings": out}
    # a forecourt's tiles (commercial_kit/petrol.py), inlined for Build's pumps.py
    for key, built_name in (("fuel", "fuel.json"), ("pub_props", "pub_props.json")):
        path = os.path.join(COMMERCIAL_KIT, "built", built_name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                regional[key] = json.load(f)    # a forecourt's, a beer garden's tiles (pumps.py, beer_gardens.py)
    path = os.path.join(map_dir, "regional.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(regional, f, indent=1)
    print(f"wrote {path}: {len(out)} buildings")
    print(f"  passages through buildings (arches): {len(arches)} buildings, "
          f"{sum(len(c) for c in arches.values())} squares")
    print("  style chosen by:", why)
    print("  house colours (palette colour_sets):", colours)
    print("  house parts (upper floor walls, porches, bays):", parts)
    print("  styles:", dict(Counter(e.get("style") for e in out.values())))
    print(f"  shop fronts: {shopfronts}", dict(Counter(e["shopfront"] for e in out.values() if "shopfront" in e)))
    print("  UK shop fronts (commercial_kit):", uk_fronts)
    print("  industrial units (commercial_kit):", units_made)
    print("  farm buildings (commercial_kit):", farm_made)
    print("  repair garages (commercial_kit):", garages_made)
    print("  garages and lock-ups (garages package):", lockups_made)
    print("  pubs' kinds (fitout_uk):", pub_kinds)
    print("  pubs (commercial_kit):", pubs_made)
    print("  telephone exchanges (commercial_kit):", exchanges_made)
    print("  shop trades for Build's rooms (names.py):", trades_made)
    print("  with storeys:", sum(1 for e in out.values() if "levels" in e),
          f"({guessed} of them from the buildings round them: the LiDAR did not see them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
