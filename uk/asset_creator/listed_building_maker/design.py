"""One listed building's design: its listing read against its LiDAR and outline.

`design(reading, entry, lidar, palette)` -> a spec dict:
  style      "uk_<wall>__<roof>__<window>": the wall the text names (WALL_KIT:
             a house wall kit of makers/wall_kit.py, or a palette stand-in),
             its roof covering (ROOF_KIT: makers/roof_kit.py) and its windows
             (makers/window_kit.py: from the text, else by date); `style_spec`
             turns the name into a palette style. Left out where the text names
             no wall and no roof (the building keeps export_regional's style).
  levels     storeys: the text's, unless the LiDAR's differ by more than one
             (then the LiDAR's: the text may describe a lower front range);
             the text's attic is the roof planner's, not an extra storey.
  door       doors_uk_01's door for the front (DOOR_FOR, else by era).
  needs      the assets this building wants that are still to make.
  notes      where text and LiDAR disagree, for the report.

Lookup tables only (feedback: closed problems as tables). The order of
WALL_ORDER says which material is the face seen when a text names several:
render and paint cover what is under them; brick refronts a timber frame.
"""
from __future__ import annotations

import re

import assets as AS
import lexicon as L

WALL_ORDER = ["wall.render", "wall.painted_brick", "wall.red_brick", "wall.flint", "wall.stone",
              "wall.timber_frame", "wall.weatherboard", "wall.tile_hung", "wall.blue_brick"]
BARN_ORDER = ["wall.weatherboard", "wall.red_brick", "wall.flint", "wall.timber_frame", "wall.stone",
              "wall.render", "wall.painted_brick", "wall.tile_hung", "wall.blue_brick"]
# Wall material -> the house wall kit (Tile_creator/build/sheets/<group>/walls_house_uk_01_<kit>),
# or a palette style where there is no kit (stone: vanilla's; polychrome Victorian brick: uk_victorian_poly).
WALL_KIT = {"wall.render": "render_white", "wall.painted_brick": "brick_painted", "wall.red_brick": "brick_flemish",
            "wall.flint": "flint", "wall.stone": "stone", "wall.timber_frame": "timber_white",
            "wall.weatherboard": "weatherboard_white", "wall.tile_hung": "tile_hung", "wall.blue_brick": "brick_chequer"}
LIGHT = {"render_white", "render_cream", "brick_painted", "timber_white", "weatherboard_white"}
KITS = {"brick_flemish", "brick_painted", "brick_chequer", "render_white", "render_cream", "timber_white",
        "timber_brick", "flint", "tile_hung", "weatherboard_black", "weatherboard_white"}
CREAM = re.compile(r"\b(cream|ochre|buff|yellow)\b", re.I)
# A granary on staddle stones ("Timber-framed small granary on 9 staddles"): the
# commercial kit's boarding over the gap under its floor (commercial_kit/farm.py).
STADDLE = re.compile(r"\bstaddle", re.I)
NOGGING = re.compile(r"brick[- ]?nogg|brick infill|infilled? (with|in) brick|brick panels", re.I)
# A flint house's stacks are red brick (its dressings' brick), not stone (style review, 2026-11-16).
CHIMNEY = {"stone": "fixtures_fireplaces_01_068",
           # (chimneys, 2026-11-17) housing_kit/roof_details.py's stacks: a brick front's own brick, else
           # the warm stock brick (vanilla's 064 read pink against the clay roofs)
           "brick_flemish": "fixtures_chimneys_uk_01_001", "brick_chequer": "fixtures_chimneys_uk_01_001",
           "flint": "fixtures_chimneys_uk_01_001", "brick_painted": "fixtures_chimneys_uk_01_001"}
CHIMNEY_STOCK = "fixtures_chimneys_uk_01_000"

# Victorian brick with bands or dressings of another colour: the palette's polychrome style.
POLYCHROME = re.compile(r"polychrom|(yellow|buff|blue|gault) brick (bands?|dressings|banding)|"
                        r"bands? of (yellow|buff|blue) brick", re.I)
GEORGIAN = (1714, 1840)
ROOF_KIT = {"roof.plain_tile": "tile", "roof.slate": "slate", "roof.stone_slate": "slate", "roof.thatch": "thatch"}
# makers/window_kit.py WINDOWS, in its order (a window's West sprite is slot 2 k).
WINDOW_KIT = ["sash_georgian", "sash_victorian", "casement", "casement_leaded", "mullion", "sash_arched"]
# doors_uk_01's doors (Knoxmap/knoxbuild/regional_uk.py DOOR_STYLES).
DOOR_FOR = [("door.boarded", "oak_cottage"), ("door.six_panel", "hardwood_fanlight"),
            ("door.fanlight", "hardwood_fanlight"), ("door.four_panel", "black_victorian"),
            ("door.panelled", "black_victorian")]
# By era (style review, 2026-11-16): a boarded oak door before the Georgian, a fanlit
# hardwood door to 1840, a dark four-panel Victorian (one of these by list entry), a
# glazed Edwardian, the 1930s sunburst fanlight, uPVC after. A cottage before 1840 keeps
# its boarded door (design: COTTAGE_KINDS); a "panelled door" before 1840 is the fanlit one.
DOOR_BY_ERA = [(1714, "oak_cottage"), (1840, "hardwood_fanlight"),
               (1901, ("black_victorian", "green_victorian", "red_victorian")),
               (1919, "blue_edwardian"), (1945, "hardwood_fanlight"), (9999, "white_upvc")]
COTTAGE_KINDS = ("cottage", "barn")
WINDOW_BY_ERA = [(1700, "casement_leaded"), (1840, "sash_georgian"), (9999, "sash_victorian")]
MAX_LEVEL_GAP = 1


def _by_era(table, era):
    return next(v for until, v in table if (era or 1800) < until)


def _first(reading: L.Reading, feats: list[str]) -> str | None:
    """Of these features (old, front), the one the text names first."""
    found = [(reading.body.find(reading.hits[f][0].quote), f) for f in feats if reading.has(f)]
    return min(found)[1] if found else None


WALLING = re.compile(r"\bwall(ing|s)\b|\bbrickwork\b", re.I)


FACED = re.compile(r"\b(faced (in|with)|refaced (in|with)|refronted (in|with)?|the front is|front(age)? (is|of))\b", re.I)


def wall_of(reading: L.Reading) -> str | None:
    """The main wall material: what the front is faced with ("Timber-framed
    house, faced with brickwork"; "The front is painted brickwork"), else the
    first one named in the text's first sentence about its walling ("Walling is
    in flint, with ... some brickwork"), else by WALL_ORDER (BARN_ORDER)."""
    faced = None                                        # the last one says it best ("faced with
    for m in FACED.finditer(reading.body):              # brickwork ... The front is painted brickwork")
        rest = reading.body[m.end():m.end() + 50]
        named = [(L.FEATURES_RX[f].search(rest).start(), f) for f in WALL_ORDER if L.FEATURES_RX[f].search(rest)]
        if named:
            faced = min(named)[1]
    if faced:
        return faced
    found = []
    for f in WALL_ORDER:
        for h in reading.hits.get(f, ()):
            if h.scope == "front" and not h.modern and WALLING.search(h.quote):
                found.append((reading.body.find(h.quote), L.FEATURES_RX[f].search(h.quote).start(), f))
    if found:
        return min(found)[2]
    order = BARN_ORDER if reading.kind == "barn" else WALL_ORDER
    return next((f for f in order if reading.has(f)), None)


# SR4 (style review, 2026-11-16): a listed style's parts besides its wall, roof and windows, as
# the palette's own styles carry them (palette fields: export_regional.house_parts reads them, and
# apply.py's listed_parts sets them on a listed building in place of its old style's):
# - eaves gutters on every roof but thatch ("missing the horizontal drain pipe" on listed brick
#   and lime render): cast iron, as the palette's Georgian to Edwardian styles (a palette or
#   vanilla wall's style keeps its own);
# - white-painted casements in a timber frame or white boarding ("the windows should be white"),
#   the kit's white casement in place of its dark leaded one;
# - a Georgian brick front's dressings ("missing external ornamentation"; the ED parts of
#   uk_georgian_town): stone keystone heads (gauged red ones were lost red on red), stone cills,
#   a plain white eaves cornice (dentils read as a row of dots), a projecting plinth, a doorcase;
# - a tarred weatherboard front's white heads, cills and bargeboards on a red brick plinth ("needs
#   more contrast").
LISTED_GUTTER = "cast_iron"
LISTED_SOIL = "cast_iron"     # drains package (2026-11-17): a listed home's soil stack (none under thatch:
                              # its overhang stands out past the stack's top and vent)
WHITE_CASEMENTS = {"timber_white", "timber_brick", "weatherboard_white"}
GEORGIAN_BRICK = {"brick_flemish", "brick_chequer"}
GEORGIAN_WINDOWS = {"sash_georgian", "sash_arched"}
GEORGIAN_PARTS = {"window_heads": "keystone_stone", "cills": "stone", "wall_trim": {"cornice": "cornice_white"},
                  "plinth": "plinth_flemish", "porch": "doorcase"}
TARRED_PARTS = {"window_heads": "lintel_painted", "cills": "painted", "wall_trim": {"plinth": "plinth_brick"},
                "bargeboards": "plain_white"}


def listed_parts(wall: str, roof: str, window: str) -> dict:
    """The palette fields a listed kit style "uk_<wall>__<roof>__<window>" carries (above)."""
    out = {"gutter": "none" if roof == "thatch" else LISTED_GUTTER, "soil_stack": "none" if roof == "thatch" else LISTED_SOIL}
    if wall in WHITE_CASEMENTS and window == "casement_leaded":
        out["window"] = f"fixtures_windows_uk_01_{2 * WINDOW_KIT.index('casement'):03d}"
    for want, parts in ((wall in GEORGIAN_BRICK and window in GEORGIAN_WINDOWS, GEORGIAN_PARTS),
                        (wall == "weatherboard_black", TARRED_PARTS)):
        if want:
            out.update({k: dict(v) if isinstance(v, dict) else v for k, v in parts.items()})
    return out


LISTED_WALL = "listed_wall_"
LISTED_WALL_FIELDS = ("wall", "shaped", "caps", "caps_shallow", "caps_30")


OVERHANG_WALLS = {"timber_white", "timber_brick"}       # SR5: timber frames whose tile roofs overhang


def style_spec(name: str, palette: dict) -> dict:
    """A palette `add` spec for a style name "uk_<wall>__<roof>__<window>"
    (roof and window may be empty: the wall style's own); a kit wall's with
    its listed_parts."""
    wall, roof, window = name[3:].split("__")
    if wall in KITS:
        sheet = f"walls_house_uk_01_{wall}"
        spec = {"like": "brick", "wall": f"{sheet}_000", "shaped": f"{sheet}_016", "caps": f"{sheet}_048",
                "caps_shallow": f"{sheet}_066", "caps_30": f"{sheet}_074", "roof_from": "brick",   # wall_kit.FIRST
                "trim_from": "timber",                    # no trim: vanilla brick's dark storey trim shows on render
                "grime": wall not in LIGHT,               # nor its soot line at each storey's foot
                "shutters": False,                        # nor outside shutters (American)
                "chimney": CHIMNEY.get(wall, CHIMNEY_STOCK)}
        # SR8 (2026-11-17): the palette's listed_wall_<wall> style swaps the drawn sheet for the
        # game's own wall set (white weatherboard on vanilla's clapboard) while its wall_set is
        # "vanilla"; "kit" keeps the drawn one
        game = {s["name"]: s for s in palette.get("add", [])}.get(LISTED_WALL + wall) or {}
        if game.get("wall_set") == "vanilla":
            spec.update({k: game[k] for k in LISTED_WALL_FIELDS if game.get(k)})
    else:
        added = {s["name"]: s for s in palette.get("add", [])}
        spec = dict(added.get(wall) or {"like": wall})
    spec["name"] = name
    if roof:
        spec["roof_from"] = "brick"                       # roofs_02's slots, the kit's sheets in their place
        spec["roof_sheet"], spec["roof_sheet_30"] = f"roofs_uk_01_{roof}", f"roofs_30_uk_01_{roof}"
    if window:
        spec["window"] = f"fixtures_windows_uk_01_{2 * WINDOW_KIT.index(window):03d}"
    if wall in KITS:
        spec.update(listed_parts(wall, roof, window))
    else:                                 # a palette or vanilla wall (stone): its gutter, none under thatch
        spec["gutter"] = "none" if roof == "thatch" else spec.get("gutter") or LISTED_GUTTER
    # SR5 (2026-11-17): a thatch, and a timber frame's plain tile, carried a little past the
    # walls (the user: "the roof overhang would really work here"; regional_uk.overhang_kit)
    if roof == "thatch" or (roof == "tile" and wall in OVERHANG_WALLS):
        spec["eaves_overhang"] = roof
    spec["by_id_only"] = True
    return spec


def window_of(reading: L.Reading) -> str:
    """The windows the text names; "" for a church (traceried, Gothic: its
    style's own windows until there is a church kit)."""
    if reading.kind == "church":
        return ""
    era = reading.era
    if reading.has("window.mullion"):
        return "mullion"
    if reading.has("window.round_headed") and not reading.has("window.casement"):
        return "sash_arched"
    if reading.has("window.sash"):
        victorian = re.search(r"victorian sash|2[- ]over[- ]2|plate glass", reading.body, re.I)
        return "sash_victorian" if victorian or (era or 1800) >= 1840 else "sash_georgian"
    if reading.has("window.casement") or reading.has("window.leaded"):
        return "casement_leaded" if reading.has("window.leaded") or (era or 1800) < 1700 else "casement"
    return _by_era(WINDOW_BY_ERA, era)


TIMBER_PORCH = re.compile(r"(timber|oak|gabled|tiled|weather[- ]?boarded|rustic)\W+(\w+\W+){0,3}porch|porch\W+(\w+\W+){0,4}(timber|oak|gabled|tiled)", re.I)
CLASSICAL_PORCH = re.compile(r"\b(doric|tuscan|ionic|corinthian)\b|\bporch of \d+ columns|\bcolumned porch", re.I)


def surround_of(reading: L.Reading) -> str | None:
    """The front door's doorcase, hood or porch (makers/doorway_kit.py), from the listing."""
    if reading.has("door.porch"):
        # A porch the text gives columns or an order is the columned one, whatever
        # the building's date (The George, C15 with a Greek Doric porch).
        if CLASSICAL_PORCH.search(reading.body):
            return "porch"
        cottage = reading.kind in ("cottage", "farmhouse") or (reading.era or 1800) < 1700
        return "porch_timber" if TIMBER_PORCH.search(reading.body) or cottage else "porch"
    if reading.has("door.doorcase") or reading.has("door.pediment"):
        return "doorcase"
    if reading.has("door.hood"):
        return "hood"
    return None


def trims_of(reading: L.Reading, style: str | None) -> dict:
    """Plinth, first-floor band and eaves cornice (makers/trim_kit.py) the
    listing names: painted on render and painted brick, stone or brick on brick."""
    painted = bool(style) and any(k in style for k in ("render", "painted", "cream", "timber_white"))
    out = {}
    if reading.has("trim.plinth"):
        out["plinth"] = "plinth_black" if painted else "plinth_brick"
    elif painted and reading.kind in ("cottage", "farmhouse"):
        # a painted or rendered cottage's black-painted plinth, named or not (build round 6, 2026-11-16)
        out["plinth"] = "plinth_black"
    if reading.has("trim.band"):
        out["band"] = "band_white" if painted else "band_stone"
    if reading.has("trim.cornice"):
        out["cornice"] = "cornice_white" if painted else "cornice_stone"
    if reading.has("roof.parapet"):
        out["parapet"] = "parapet_white" if painted else "parapet_brick"
    return out


def wall_kit(reading: L.Reading, wall: str | None) -> str | None:
    if wall is None:
        return "stone" if reading.kind == "church" else None
    kit = WALL_KIT[wall]
    era = reading.era or 1800
    if wall == "wall.red_brick" and era >= GEORGIAN[1]:
        # (was the palette's vanilla "victorian", American siding: style review, 2026-11-16)
        return "uk_victorian_poly" if POLYCHROME.search(reading.body) else "brick_flemish"
    if wall == "wall.red_brick" and (reading.has("wall.blue_brick") or GEORGIAN[0] <= era):
        return "brick_chequer"      # Georgian brick: Flemish bond with grey headers (north Hampshire's)
    if wall == "wall.render" and CREAM.search(reading.body):
        return "render_cream"
    if wall == "wall.timber_frame" and NOGGING.search(reading.body):
        return "timber_brick"
    if reading.kind == "barn" and STADDLE.search(reading.body):
        return "granary_staddle"            # on staddles, whatever its walling ("Timber-framed small granary on 9 staddles")
    if wall == "wall.weatherboard" and reading.kind == "barn":
        return "weatherboard_black"
    return kit


def design(reading: L.Reading, entry: dict, lidar: dict | None, palette: dict) -> dict:
    spec = {"entry": entry["entry"], "name": entry["name"], "grade": entry["grade"], "kind": reading.kind,
            "era": reading.era, "notes": []}
    # walls, roof and windows
    wall = wall_of(reading)
    if reading.kind == "barn" and wall == "wall.timber_frame" and reading.has("wall.weatherboard"):
        wall = "wall.weatherboard"      # a barn's frame is seen as its boarding ("timber-framed ... weather-boarded walls")
    base = wall_kit(reading, wall)
    roof = _first(reading, list(ROOF_KIT))
    if roof == "roof.slate" and reading.has("roof.plain_tile") and (reading.era or 1800) < GEORGIAN[1]:
        roof = "roof.plain_tile"        # a Georgian house's main roof is tile, slate on a later range (north Hampshire)
    if base or roof:
        base = base or (lidar or {}).get("style") or "brick_flemish"
        window = window_of(reading)
        spec["style"] = f"uk_{base}__{ROOF_KIT.get(roof, '')}__{window}"
        spec["wall"], spec["roof"], spec["window"] = wall, roof, window
    if reading.kind == "barn" and not any(f.startswith("window.") for f in reading.features()):
        spec["blank"] = True            # a barn or granary whose listing names no windows has none
    # storeys
    text, seen = reading.storeys, (lidar or {}).get("levels")
    if text and (seen is None or abs(text - seen) <= MAX_LEVEL_GAP or (reading.attic and seen == text + 1)):
        spec["levels"] = text
        spec["levels_from"] = "listing" if seen in (None, text) else f"listing (LiDAR {seen})"
    elif seen:
        spec["levels"] = seen
        spec["levels_from"] = "LiDAR"
        if text:
            spec["notes"].append(f"listing says {text} storeys, LiDAR {seen}: LiDAR kept")
    spec["attic"] = reading.attic
    # front door
    door = next((d for f, d in DOOR_FOR if reading.has(f)), None)
    early = (reading.era or 1800) < GEORGIAN[1]
    if door == "black_victorian" and early and not reading.has("door.four_panel"):
        door = "hardwood_fanlight"      # a Georgian "panelled door"
    # (a barn's door, unnamed, is boarded: a fanlit hardwood door went on a granary; so is a cottage's before 1840)
    if not door and (reading.kind == "barn" or (reading.kind in COTTAGE_KINDS and early)):
        spec["door"] = "oak_cottage"
    else:
        spec["door"] = door or _by_era(DOOR_BY_ERA, reading.era)
        if isinstance(spec["door"], tuple):     # one of several, by list entry
            spec["door"] = spec["door"][int(re.sub(r"\D", "", str(entry["entry"])) or 0) % len(spec["door"])]
    spec["door_from"] = "listing" if door else "era"
    spec["door_surround"] = surround_of(reading)
    spec["wall_trim"] = trims_of(reading, spec.get("style"))
    # what is still missing for it
    spec["needs"] = [f for f in reading.features() if AS.BY_ID.get(f) and AS.BY_ID[f].state in ("missing", "uk_sheet")]
    return spec
