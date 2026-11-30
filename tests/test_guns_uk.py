"""KnoxMap UK: military rifles only where the map has a military site (guns.choose_uk)."""
import os
import tempfile
import unittest

from knoxbuild import guns as G


def row(kind, name="", file="a.tbx", w=10, h=10):
    return {"kind": kind, "name": name, "file": file, "tile_x": 5, "tile_y": 6, "width": w, "height": h}


class Choice(unittest.TestCase):
    def test_raf_police_are_military(self):
        got = G.choose_uk([row("house", w=30), row("police", "RAF Police", "raf.tbx")], set())
        self.assertEqual((got["file"], got["_items"]), ("raf.tbx", G.ITEMS))
        self.assertNotIn("_no_rifles", got)

    def test_a_town_police_station_has_a_shotgun(self):
        got = G.choose_uk([row("house"), row("police", "Alton Police Station", "pol.tbx")], set())
        self.assertEqual((got["file"], got["_items"]), ("pol.tbx", G.UK_ITEMS))
        self.assertTrue(got["_no_rifles"])

    def test_not_military_by_name_alone(self):
        for name in ("The Salvation Army", "Royal Air Force (RAF) Air Cadets", "Army Surplus", "Trafford House"):
            self.assertFalse(G.uk_military(row("shop", name)), name)

    def test_the_area_is_written_for_a_map_without_rifles(self):
        with tempfile.TemporaryDirectory() as d:
            out = G.write(d, "m", G.choose_uk([row("house")], set()), (10, 20), 300, size=(600, 900))
            self.assertEqual(out["no_rifles"], [3000, 6000, 600, 900])
            out = G.write(d, "m", G.choose([row("house")], set()), (10, 20), 300, size=(600, 900))
            self.assertNotIn("no_rifles", out)
            self.assertEqual(out["items"], G.ITEMS)
            self.assertTrue(os.path.exists(os.path.join(d, "m_guncache.json")))


if __name__ == "__main__":
    unittest.main()
