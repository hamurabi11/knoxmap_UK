-- KnoxMap UK: English biomes for B42's world generator, read from the map's biome maps
-- (maps/biomemap_<x>_<y>.png, written by Knoxmap's tools/uk_biome_maps.py; PLAN P6).
--
-- The red channel of a biome map picks a biome, the green one a foraging zone, both by
-- biome_map_config's pixel (zombie.iso.worldgen.maps.BiomeMap).
-- Natural ground only ("blends_natural_01_*": ours are blends_natural_01_uk0N),
-- and never over our own plants, trees, hedges, fences or garden pieces (protected).
require "WorldGen/WorldGen"
require "WorldGen/Features"
require "WorldGen/Biomes"

local F = worldgen.features

local PROTECTED = {
    "vegetation_drying*", "vegetation_farm*", "vegetation_foliage*", "vegetation_gardening*",
    "vegetation_indoor*", "vegetation_ornamental*",
    "vegetation_uk*", "e_uk*", "countryside*", "garden_uk*", "fences_uk*", "boundaries*",
    "walls_garden*", "floors_garden*", "street_*", "car_park*",
}

local function biome(plants)
    return {
        features = { PLANT = plants },
        params = {
            subbiomes = { TREE = { TREE = { worldgen.subbiomes.no_tree } } },
            landscape = { "FOREST" },
            temperature = { "MEDIUM" },
            hygrometry = { "DRY", "RAIN" },
            placements = { GENERIC = { "blends_natural_01_*" } },
            protected = PROTECTED,
        },
    }
end

-- They lay nothing: the hybrid (LOG 2026-11-12 #3) lays the ground cover into the lots
-- (tools/uk_biome_maps.py), as in game the generator laid none of it on our ground. The maps
-- are kept for their green channel, the foraging zones, which the game builds from them.
local BARE = { { f = F.NONE.none, p = 1.0 } }
for _, name in ipairs({ "uk_wood", "uk_hedge", "uk_margin", "uk_rough", "uk_lawn" }) do
    worldgen.biomes_map[name] = biome(BARE)
end

-- pixel -> biome (red) and foraging zone (green); values vanilla's table leaves free
local UK_PIXELS = {
    { pixel = 20, biome = "uk_wood", zone = "OrganicForest" },  -- (the maps' green uses 243)
    { pixel = 30, biome = "uk_hedge", zone = "Vegitation" },
    { pixel = 40, biome = "uk_margin", zone = "FarmLand" },
    { pixel = 50, biome = "uk_rough", zone = "Vegitation" },
    { pixel = 70, biome = "uk_lawn", zone = "TownZone" },
}
if biome_map_config == nil then require "metazones/BiomeMapConfig" end
for _, entry in ipairs(UK_PIXELS) do
    local have = false
    for _, e in ipairs(biome_map_config) do
        if e.pixel == entry.pixel then have = true end
    end
    if not have then table.insert(biome_map_config, entry) end
end
