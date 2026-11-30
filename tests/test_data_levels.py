"""The UK chain's data levels (KnoxMap UK: Building_types/src/area/area_conf.py; PLAN U
stage 1): at osm_lidar no extra file is read even where it is there, and an area with no
council reads no EPC (not Hart's); a home count from OSM's house numbers; a home with
no era takes a look by its built form; with no OS Open Roads every link is OSM's alone."""
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import ukdirs  # noqa: E402 - KnoxMap UK: where Building_types is, in either layout
sys.path.insert(0, ukdirs.UK_SRC)
sys.path.insert(0, os.path.join(HERE, ".."))

from area import area_conf, subtypes  # noqa: E402
from buildings.addresses import house_numbers  # noqa: E402
from roadgraph import osroads  # noqa: E402


def area(tmp, name, conf=None, files=(), councils=()):
    a = os.path.join(tmp, name)
    os.makedirs(a)
    if conf is not None:
        json.dump(conf, open(os.path.join(a, "area.json"), "w"))
    for f in files:
        open(os.path.join(a, f), "w").close()
    for c in councils:
        os.makedirs(os.path.join(tmp, c), exist_ok=True)
    return a


class Levels(unittest.TestCase):
    def test_full_reads_what_is_there(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = area(tmp, "town_core", {"council": "hart"}, ["uprn.csv"], ["hart"])
            self.assertEqual(area_conf.extra(a, "uprn.csv"), os.path.join(a, "uprn.csv"))
            self.assertIsNone(area_conf.extra(a, "os_roads.geojson"))
            self.assertEqual(area_conf.epc_dir(a), os.path.normpath(os.path.join(tmp, "hart")))

    def test_osm_lidar_reads_no_extra_file_even_when_there(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = area(tmp, "town_osm", {"data": "osm_lidar", "council": "hart"},
                     ["uprn.csv", "os_roads.geojson", "inspire_town.geojson"], ["hart"])
            self.assertIsNone(area_conf.extra(a, "uprn.csv"))
            self.assertIsNone(area_conf.extra(a, "os_roads.geojson"))
            self.assertIsNone(area_conf.epc_dir(a))
            self.assertTrue(area_conf.is_extra(os.path.join(a, "inspire_town.geojson")))

    def test_osm_only_reads_no_extra_file_and_no_lidar(self):
        # ARRAN-1: ground outside England; the LiDAR is never asked for, even by a step that tries
        from area import roofs
        from uk_pipeline import NEEDS_LIDAR
        with tempfile.TemporaryDirectory() as tmp:
            a = area(tmp, "arran_test", {"data": "osm_only", "council": "hart"},
                     ["uprn.csv", "os_roads.geojson"], ["hart"])
            self.assertIsNone(area_conf.extra(a, "uprn.csv"))
            self.assertIsNone(area_conf.epc_dir(a))
            self.assertFalse(area_conf.has_lidar(a))
            self.assertTrue(area_conf.has_lidar(area(tmp, "t2", {"data": "osm_lidar"})))
            self.assertTrue(area_conf.has_lidar(area(tmp, "t3")))
            with self.assertRaises(RuntimeError):
                roofs.mosaic("dtm", (0, 0, 10, 10), os.path.join(a, "lidar"))
            self.assertFalse(os.path.exists(os.path.join(a, "lidar")))
            self.assertTrue({"trees", "hedgerows", "roof_plan", "decks", "listed"} <= NEEDS_LIDAR)

    def test_no_council_no_epc(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = area(tmp, "elsewhere_core", councils=["hart"])
            self.assertEqual(area_conf.level(a), "full")
            self.assertIsNone(area_conf.epc_dir(a))

    def test_town_from_settings_else_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(area_conf.town(area(tmp, "alton_osm")), "alton")
            self.assertEqual(area_conf.town(area(tmp, "x_core", {"town": "Odiham"})), "odiham")

    def test_a_bad_level_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                area_conf.level(area(tmp, "t", {"data": "osm"}))


class HouseNumbers(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(house_numbers("12"), 1)
        self.assertEqual(house_numbers("4a"), 1)
        self.assertEqual(house_numbers("1;3;5"), 3)
        self.assertEqual(house_numbers("2-8"), 4)        # one side of the street
        self.assertEqual(house_numbers("1-4"), 4)        # both sides
        self.assertEqual(house_numbers("1-999"), 30)     # capped


class NoEra(unittest.TestCase):
    def b(self, form, **kw):
        return dict({"form": form, "btag": "yes", "era": "", "area_m2": 80.0}, **kw)

    def test_by_built_form(self):
        self.assertEqual(subtypes.subtype_of(self.b("mid_terrace"))[0], "unknown_terrace")
        self.assertEqual(subtypes.subtype_of(self.b("semi"))[0], "unknown_semi")
        self.assertEqual(subtypes.subtype_of(self.b("detached"))[0], "unknown_detached")
        self.assertEqual(subtypes.subtype_of(self.b("multi_unit"))[0], "unknown_flats")
        self.assertEqual(subtypes.subtype_of(self.b("detached"), roof={"storeys_lidar": "1"})[0], "unknown_bungalow")

    def test_an_era_still_wins(self):
        self.assertEqual(subtypes.subtype_of(self.b("mid_terrace", era="pre1900"))[0], "vic_terrace")

    def test_every_unknown_look_is_styled(self):
        pal = json.load(open(os.path.join(ukdirs.UK, "palettes", "english.json"),
                             encoding="utf-8"))
        for k in subtypes.SUBTYPES:
            if k.startswith("unknown_"):
                self.assertTrue(pal["subtype_styles"].get(k), k)


class TownCottage(unittest.TestCase):
    """A small pre-1900 terrace house on the street line in the old core (listed buildings
    near it, by data): a town cottage, each house of its row in its own render colour
    (Church Street, Alton, 2026-11-16)."""

    def b(self, **kw):
        return dict({"form": "mid_terrace", "btag": "house", "era": "pre1900", "area_m2": 47.0,
                     "setback_m": 5.3, "nhle_150m": 9}, **kw)

    def test_the_rule(self):
        two = {"storeys_lidar": "2"}
        self.assertEqual(subtypes.subtype_of(self.b(), roof=two)[0], "town_cottage")
        self.assertEqual(subtypes.subtype_of(self.b(nhle_150m=2), roof=two)[0], "vic_terrace")       # not the old core
        self.assertEqual(subtypes.subtype_of(self.b(area_m2=110.0), roof=two)[0], "vic_terrace")     # too big
        self.assertEqual(subtypes.subtype_of(self.b(setback_m=12.0), roof=two)[0], "vic_terrace")    # set back
        self.assertEqual(subtypes.subtype_of(self.b(form="detached"), roof=two)[0], "vic_cottage")   # not a terrace
        self.assertEqual(subtypes.subtype_of(self.b(setback_m=3.5), roof={"storeys_lidar": "3"})[0],
                         "georgian_townhouse")                                                      # tall
        self.assertEqual(subtypes.subtype_of(self.b(), roof={"storeys_lidar": "3"})[0], "vic_terrace")

    def test_the_listed_rule(self):
        reading = SimpleNamespace(era=1810, storeys=2, has=lambda f, scope="front": f == "wall.render")
        self.assertEqual(subtypes.listed_subtype(self.b(), reading)[0], "town_cottage")
        self.assertEqual(subtypes.listed_subtype(self.b(list_max_m2=170.0), reading)[0], "georgian_townhouse")
        plain = SimpleNamespace(era=1810, storeys=2, has=lambda f, scope="front": False)
        self.assertEqual(subtypes.listed_subtype(self.b(), plain)[0], "georgian_townhouse")

    def test_styled_and_coloured(self):
        pal = json.load(open(os.path.join(ukdirs.UK, "palettes", "english.json"), encoding="utf-8"))
        names = {s["name"] for s in pal["palette"]["add"]}
        self.assertTrue(pal["subtype_styles"]["town_cottage"])
        self.assertLessEqual(set(pal["colour_sets"]["uk_town_cottage"]), names)
        self.assertEqual(set(pal["subtype_styles"]["town_cottage"]), set(pal["colour_sets"]["uk_town_cottage"]))

    def test_neighbours_differ(self):
        from regional.export_regional import house_colours
        fam = ["c_a", "c_b", "c_c"]
        pal = {"colour_sets": {"cot": fam}}
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "buildings.csv"), "w", encoding="utf-8") as f:
                f.write("osm_id,group,lat,lon\n")
                for oid in ("13", "11", "12", "14"):      # 11-14 along the row, west to east
                    f.write(f"{oid},7,51.15,{-0.9750 + 0.0001 * (int(oid) - 11)}\n")
            out = {oid: {"style": "c_a"} for oid in ("11", "12", "13", "14", "20")}
            out["20u0"], out["20u1"], out["20p1"] = {"style": "c_a"}, {"style": "c_a"}, {"style": "c_a"}
            out["30"] = {"style": "uk_other"}
            feats = [{"properties": {"osm_id": "20u0", "parent_osm_id": "20", "unit": 0}},
                     {"properties": {"osm_id": "20u1", "parent_osm_id": "20", "unit": 1}},
                     {"properties": {"osm_id": "20p1", "parent_osm_id": "20", "piece": 1}}]
            got = house_colours(out, pal, tmp, feats)
        row = [out[k]["style"] for k in ("11", "12", "13", "14")]
        self.assertTrue(all(a != b for a, b in zip(row, row[1:])), row)
        self.assertNotEqual(out["20u0"]["style"], out["20u1"]["style"])
        self.assertEqual(out["20p1"]["style"], out["20"]["style"])
        self.assertEqual(out["30"]["style"], "uk_other")
        self.assertEqual(got["house"], 5)


class FormFromTags(unittest.TestCase):
    def test_a_single_outline_by_its_tag_without_uprns(self):
        from area.features import refine_with_tags
        blds = [{"btag": t, "form": "detached"} for t in ("terrace", "semidetached_house", "apartments", "house")]
        blds.append({"btag": "terrace", "form": "detached", "uprn_count": 1})   # UPRNs counted: theirs stands
        refine_with_tags(blds)
        self.assertEqual([b["form"] for b in blds],
                         ["terrace_row", "semi_pair", "multi_unit", "detached", "detached"])


class SetupArea(unittest.TestCase):
    def test_the_councils_inspire_zip_by_name(self):
        from area import setup_area
        with tempfile.TemporaryDirectory() as tmp:
            for f in ("East_Hampshire_District_Council.zip", "City_of_Westminster.zip", "Hart_District_Council.zip"):
                open(os.path.join(tmp, f), "w").close()
            was, setup_area.INSPIRE_DIR = setup_area.INSPIRE_DIR, tmp
            try:
                self.assertTrue(setup_area.inspire_zip("East Hampshire").endswith("East_Hampshire_District_Council.zip"))
                self.assertTrue(setup_area.inspire_zip("Westminster").endswith("City_of_Westminster.zip"))
                self.assertIsNone(setup_area.inspire_zip("Rushmoor"))
            finally:
                setup_area.INSPIRE_DIR = was
        self.assertEqual(setup_area.slug("East Hampshire"), "east_hampshire")


class NoOsRoads(unittest.TestCase):
    def test_every_link_is_osms_alone(self):
        links = [SimpleNamespace(cls="service", tags={"name": "Back Lane"}, ways=[1]),
                 SimpleNamespace(cls="residential", tags={}, ways=[2, 3])]
        rep = osroads.conflate(links, None, [], log=lambda *a: None)
        self.assertEqual([e["link"] for e in rep["osm only"]], [0, 1])
        self.assertEqual(rep["matched"], 0)
        self.assertEqual([l.cls for l in links], ["service", "residential"])


if __name__ == "__main__":
    unittest.main()
