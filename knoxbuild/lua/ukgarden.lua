-- KnoxMap UK: the gardens' pieces that work in game (Building_types/src/gardens, asset_creator's
-- garden_uk_01). The Dalek compost bin (garden_uk_01_2) is a composter, as vanilla's MOCompost.lua makes
-- one of its own: the map lays it as a plain tile, this makes it an IsoCompost with its own picture.
if isClient() then return end

local PRIORITY = 5

local function compost(object)
    local square = object:getSquare()
    local javaObject = IsoCompost.new(getWorld():getCell(), square, object:getSprite())
    javaObject:setCompost(ZombRand(0, 10))
    local index = object:getObjectIndex()
    square:transmitRemoveItemFromSquare(object)
    square:AddSpecialObject(javaObject, index)
    javaObject:transmitCompleteItemToClients()
end

MapObjects.OnNewWithSprite("garden_uk_01_2", compost, PRIORITY)
