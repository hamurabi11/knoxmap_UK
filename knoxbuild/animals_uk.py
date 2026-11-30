"""Farm animals on a KnoxMap UK map: the herds' Ranch zones into the WorldEd project.

Build 42 puts livestock on a map through zones of type "Ranch" in its objects.lua, named by a
key of the game's RanchZoneDefinitions (media/lua/shared/Definitions/animal: sheep, sheeplarge,
cow, cowlarge, pig, chicken ...). When a zone's chunks first load fully, Java
(RandomizedRanchBase) rolls the sandbox's Animal Spawn Chance, then puts that key's animals -
females minFemaleNb..maxFemaleNb, a male by maleChance, a breed, babies by chanceForBaby - on
free squares in the zone, and makes the zone an animal designation zone. Once only.

Building_types/src/ground/field_life.py decides the herds (a grass field's head count by its
area, in herds) and writes <map>_ranch.json; this turns its zones into Ranch objects in the
project (world.render_pzw writes them as the parking stalls and town zones), and
tools/make_map_mod.py writes every project object into objects.lua:
    { name = "sheeplarge", type = "Ranch", x = ..., y = ..., z = 0, width = 30, height = 30 },
"""
from __future__ import annotations

import json
import os

from .world import CELL_SIZE, Zone

RANCH = "Ranch"
KEYS = {"sheep", "sheepsmall", "sheeplarge", "cow", "cowlarge", "pig", "pigsmall", "piglarge", "chicken",
        "chickensmall", "chickenbig", "turkey", "turkeysmall", "turkeylarge", "notchicken", "notchickenlarge"}


def ranch_zones(out_dir: str, map_name: str) -> list[Zone]:
    """The map's Ranch zones from <map>_ranch.json (none without it, or with UK assets off); a
    zone kept to its own cell (WorldEd's objects are a cell's)."""
    from .assets_uk import off as uk_off
    path = os.path.join(out_dir, f"{map_name}_ranch.json")
    if uk_off(out_dir) or not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as fh:
            rows = json.load(fh).get("zones") or []
    except (OSError, ValueError, AttributeError):
        return []
    out = []
    for r in rows:
        try:
            name, x, y, w, h = str(r["name"]), int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
        except (KeyError, TypeError, ValueError):
            continue
        if name not in KEYS or w <= 0 or h <= 0 or x < 0 or y < 0:
            continue
        w = min(w, (x // CELL_SIZE + 1) * CELL_SIZE - x)
        h = min(h, (y // CELL_SIZE + 1) * CELL_SIZE - y)
        out.append(Zone(RANCH, x, y, w, h, name))
    return out
