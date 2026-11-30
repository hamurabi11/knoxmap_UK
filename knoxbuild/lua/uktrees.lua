-- KnoxMapUK trees: seasonal foliage for the e_uk* tree sheets (uk_trees.py).
-- Vanilla's erosion (NatureTrees) only dresses its own 11 species; this does the same for ours:
-- the map places any frame of a tree, it is set back to its bare base, and it gets the foliage of the
-- season shown. API used, all in vanilla's own Lua: getErosion():getSeasons() with getSeason,
-- getSeasonDay, getSeasonDays (client/erosion/debug/DebugDemoTime.lua); obj:clearAttachedAnimSprite()
-- (shared/Moveables/ISMoveableSpriteProps.lua); obj:AttachExistingAnim(getSprite(name), 0, 0, false,
-- 0, false, 0) (server/ClientCommands.lua, ISShovelGround.lua).
local KIND = {}   -- sheet -> "n" | "j" | "x"
for _, sp in ipairs({"oak", "oak_parkland", "ash", "beech", "horsechestnut", "sycamore", "willow"}) do
    KIND["e_uk" .. sp .. "_1"] = "n"; KIND["e_uk" .. sp .. "JUMBO_1"] = "j"
    KIND["e_uk" .. sp .. "JUMBOXL_1"] = "x"; KIND["e_uk" .. sp .. "JUMBOXXL_1"] = "x"
end
-- ErosionCategory.currentSeason for trees: shown 0 bare, 1 spring, 2 summer, 3 late summer, 4 autumn.
-- {first half, second half, split}; ErosionSeason 3 (SUMMER2) is not set by NatureTrees (vanilla
-- would show it bare); here it is late summer.
local DISP = { [1] = {1, 1, false}, [2] = {2, 3, true}, [3] = {3, 3, false}, [4] = {4, 0, true}, [5] = {0, 0, false} }
local PREV = { [5] = 4, [1] = 5, [2] = 1, [3] = 2, [4] = 3 }
local function shown(sq)
    local es = getErosion():getSeasons()
    local season, day, days = es:getSeason(), es:getSeasonDay(), es:getSeasonDays()
    local magic = ((sq:getX() * 7919 + sq:getY() * 104729) % 1000) / 1000
    local half = days / 2
    local cur = DISP[season] or DISP[2]
    if cur[3] and day >= half + half * magic then return cur[2] end
    if (cur[3] and day >= half * magic) or (not cur[3] and day >= days * magic) then return cur[1] end
    local p = DISP[PREV[season] or 2]
    if p[3] then return p[2] end
    return p[1]
end
local function child(kind, idx, d)
    if kind == "n" then return (d + 1) * 4 + idx % 4 end
    if kind == "j" then return (d + 1) * 2 + idx % 2 end
    return d + 1
end
local function dress(obj)
    local spr = obj:getSprite(); local name = spr and spr:getName()
    if not name then return false end
    local sheet, idx = name:match("^(.*)_(%d+)$")
    local kind = sheet and KIND[sheet]
    if not kind then return false end
    idx = tonumber(idx)
    if kind == "x" and idx > 5 then return false end    -- stumps, burnt: leave alone
    local base = (kind == "n" and idx % 4) or (kind == "j" and idx % 2) or 0
    if base ~= idx then obj:setSprite(getSprite(sheet .. "_" .. base)); idx = base end
    local d = shown(obj:getSquare())
    obj:clearAttachedAnimSprite()
    if d > 0 then
        obj:AttachExistingAnim(getSprite(sheet .. "_" .. child(kind, idx, d)), 0, 0, false, 0, false, 0)
    end
    return true
end
-- loaded trees by square ("x,y,z"), not a weak-keyed table (Kahlua): a square gone from the cell
-- (its chunk unloaded) is dropped on the next pass, and re-dressed when it loads again
local trees = {}
local function dressSquare(sq)
    local objs = sq:getObjects(); local found = false
    for i = 0, objs:size() - 1 do
        local o = objs:get(i)
        if instanceof(o, "IsoTree") and dress(o) then found = true end
    end
    return found
end
Events.LoadGridsquare.Add(function(sq)
    if dressSquare(sq) then trees[sq:getX() .. "," .. sq:getY() .. "," .. sq:getZ()] = true end
end)
Events.EveryDays.Add(function()
    local cell = getCell()
    for key in pairs(trees) do
        local x, y, z = key:match("^(%-?%d+),(%-?%d+),(%-?%d+)$")
        local sq = cell and cell:getGridSquare(tonumber(x), tonumber(y), tonumber(z))
        if not sq or not dressSquare(sq) then trees[key] = nil end
    end
end)
