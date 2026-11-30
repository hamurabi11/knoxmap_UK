-- KnoxMap UK: a mown lawn grows out. The gardens lay a striped, mown lawn (blends_natural_01_uk04, our
-- art: Building_types gardens/dress.py) over the garden's grass; nobody mows after the outbreak, so from
-- MOWN_DAYS_MIN to MOWN_DAYS_MAX days into the world (each square its own day, so a lawn goes patchy
-- before it goes) the stripes go and the grass beneath shows, which erosion then grows on as on any grass.
-- Checked as each square loads (a square the player stays beside changes when it next loads).
local MOWN = "blends_natural_01_uk04_"
local MOWN_DAYS_MIN, MOWN_DAYS_MAX = 14, 45

local function dueDay(x, y)
    local h = (x * 73856093 + y * 19349663) % 1000003
    return MOWN_DAYS_MIN + h % (MOWN_DAYS_MAX - MOWN_DAYS_MIN + 1)
end

local function growOut(sq)
    local objs = sq:getObjects()
    for i = objs:size() - 1, 0, -1 do
        local o = objs:get(i)
        local s = o:getSprite()
        local name = s and s:getName()
        if name and luautils.stringStarts(name, MOWN) then
            if getGameTime():getWorldAgeHours() / 24 >= dueDay(sq:getX(), sq:getY()) then
                sq:transmitRemoveItemFromSquare(o)
            end
            return
        end
    end
end

Events.LoadGridsquare.Add(growOut)
