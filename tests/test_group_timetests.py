"""The time-resolved tests of a group analysis (analysis/group/timetests.py): which tests a group gets, what they find on stand-in recordings, the tables,
the report, and a group's folder read back."""

import glob
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from PyATCLI.analysis import group, timewise
from PyATCLI.analysis.group import run as group_run
from PyATCLI.analysis.group.compare import ALL, ALL_ANIMALS
from PyATCLI.analysis.group.rebuild import results_from_tables
from PyATCLI.analysis.group.report import CSV_NAMES, GROUP_TABLES, read_group_notes, report_text
from PyATCLI.analysis.group.timetests import TIME_FRAMES, consecutive_of

from tests.test_group_design import entry, loader, spec, study

BOTH = {"cluster": True, "bootstrap": True}


def rows(table, **where):
    for column, value in where.items():
        table = table[table[column] == value]
    return table


class TheSettings(unittest.TestCase):
    def test_saved_only_when_asked_for(self):
        plain = spec(study())
        self.assertNotIn("time_tests", plain.to_dict())
        asked = spec(study(), time_tests={"cluster": True, "permutations": 500})
        self.assertEqual(asked.to_dict()["time_tests"], {"cluster": True, "permutations": 500})
        back = group.GroupSpec.from_dict(json.loads(json.dumps(asked.to_dict())))
        self.assertEqual(back.time_tests, asked.time_tests)
        self.assertEqual(asked.problems(), [])

    def test_what_is_wrong_is_said(self):
        self.assertIn("permutations", " ".join(spec(study(), time_tests={"cluster": True, "permutations": 5}).problems()))
        self.assertIn("unknown time test setting", " ".join(spec(study(), time_tests={"clusters": True}).problems()))

    def test_the_consecutive_threshold_follows_the_smoothing_and_the_filter(self):
        self.assertAlmostEqual(consecutive_of(spec(study())), 0.2)                                     # no smoothing here; low-passed at 5 Hz
        self.assertAlmostEqual(consecutive_of(spec(study(), pipeline={"denoise.cutoff_hz": 1.0})), 1.0)
        self.assertEqual(consecutive_of(spec(study(), time_tests={"bootstrap": True, "consecutive_s": 0.75})), 0.75)


class WithoutBeingAskedNothingChanges(unittest.TestCase):
    def test_no_tables_and_no_words(self):
        with tempfile.TemporaryDirectory() as out:
            results = group_run.run_group_analysis(spec(study(), compare="condition"), out_dir=out, load=loader())
            for name in TIME_FRAMES:
                self.assertEqual(len(getattr(results, name)), 0, name)
            self.assertEqual(glob.glob(os.path.join(out, "time_*")), [])
            self.assertNotIn("TIME-RESOLVED", report_text(results))
            self.assertNotIn("every time point", report_text(results))


class APlainGroup(unittest.TestCase):
    """Six animals, one recording each."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        entries = [entry(f"R{i}", f"/data/R{i}-x-1") for i in range(1, 7)]
        cls.results = group_run.run_group_analysis(spec(entries, time_tests=BOTH), out_dir=cls.folder.name, load=loader())

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_each_marker_is_tested_across_the_animals(self):
        tests = self.results.time_tests
        self.assertEqual(sorted(zip(tests["procedure"], tests["marker"])),
                         [("bootstrap", "lever"), ("bootstrap", "light"), ("cluster permutation", "lever"), ("cluster permutation", "light")])
        self.assertEqual(set(tests["subject"]), {ALL_ANIMALS})
        self.assertEqual(set(tests["against"]), {"baseline"})
        cluster = rows(tests, procedure="cluster permutation")
        self.assertEqual(list(cluster["n_a"]), [6, 6])
        self.assertEqual(list(cluster["p_smallest"]), [2 / 64, 2 / 64])

    def test_the_response_is_found_where_it_is(self):
        found = rows(self.results.time_clusters, marker="lever", significant=True)
        self.assertEqual(len(found), 1)
        one = found.iloc[0]
        self.assertAlmostEqual(one["start_s"], 0.0, delta=0.1)
        self.assertAlmostEqual(one["end_s"], 5.0, delta=0.1)
        self.assertEqual((one["sign"], one["p"]), (1, 2 / 64))
        band = rows(self.results.time_bands, marker="lever")
        inside = band[(band["time"] > 0.1) & (band["time"] < 4.9)]
        self.assertTrue(inside["sustained"].all())
        self.assertTrue((inside["lower"] > 0.5).all())
        self.assertFalse(band[band["time"] < -1.1]["sustained"].any())                                # the baseline window is not tested
        self.assertEqual(self.results.time_clusters["start_s"].min() >= -1.0, True)

    def test_the_tables_are_written_with_their_columns(self):
        for name in TIME_FRAMES:
            path = os.path.join(self.folder.name, CSV_NAMES[name])
            table = pd.read_csv(path, encoding="utf-8-sig")
            for column in GROUP_TABLES[name]:
                self.assertIn(column, table.columns, (name, column))

    def test_the_report_and_the_methods_say_it(self):
        text = report_text(self.results)
        self.assertIn("TIME-RESOLVED: where the response differs from its baseline", text)
        self.assertIn("6 animals", text)
        self.assertIn("cluster-based permutation tests (Maris & Oostenveld 2007)", text)
        self.assertIn("bootstrap 95% intervals", text)
        self.assertIn("at least 0.2 s", text)
        self.assertNotIn("TIME-RESOLVED COMPARISONS", text)

    def test_a_folder_read_back_says_the_same(self):
        tables = {os.path.splitext(os.path.basename(p))[0]: pd.read_csv(p, encoding="utf-8-sig") for p in glob.glob(os.path.join(self.folder.name, "*.csv"))}
        notes, software = read_group_notes(self.folder.name)
        again = results_from_tables(tables, self.results.spec.to_dict(), notes, software)
        self.assertEqual(report_text(again), report_text(self.results))
        pd.testing.assert_frame_equal(again.time_clusters[["marker", "start_s", "end_s", "p"]], self.results.time_clusters[["marker", "start_s", "end_s", "p"]],
                                      check_dtype=False)

    def test_run_twice_gives_the_same(self):
        again = group_run.run_group_analysis(self.results.spec, load=loader())
        pd.testing.assert_frame_equal(again.time_bands, self.results.time_bands)
        pd.testing.assert_frame_equal(again.time_tests, self.results.time_tests)


class TheStudy(unittest.TestCase):
    """Two animals, sucrose and extinction, four sessions each."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.spec = spec(study(sessions=4, animals=("Rat1", "Rat2")), compare="condition", time_tests=BOTH)
        cls.results = group_run.run_group_analysis(cls.spec, out_dir=cls.folder.name, load=loader())

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_within_each_animal_the_conditions_are_told_apart_where_they_differ(self):
        found = rows(self.results.time_clusters, against="level", significant=True)
        self.assertEqual(sorted(zip(found["subject"], found["marker"])), [("Rat1", "lever"), ("Rat2", "lever")])
        for _index, one in found.iterrows():
            self.assertEqual((one["stratum"], one["level_a"], one["level_b"], one["sign"]), (ALL, "sucrose", "extinction", 1))
            self.assertAlmostEqual(one["p"], 2 / 70)
            self.assertAlmostEqual(one["start_s"], 0.0, delta=0.1)
            self.assertAlmostEqual(one["end_s"], 5.0, delta=0.1)

    def test_what_cannot_pass_is_listed_and_said_once(self):
        tests = self.results.time_tests
        across = rows(tests, against="level", subject=ALL_ANIMALS)
        self.assertEqual((list(across["n_a"]), list(across["p_smallest"])), ([2, 2], [0.5, 0.5]))
        sessions = rows(tests, against="baseline", unit_kind="session", procedure="cluster permutation")
        self.assertEqual(len(sessions), 8)                                                             # 2 animals x 2 conditions x 2 markers
        self.assertEqual(set(sessions["p_smallest"]), {0.125})
        self.assertEqual(int(rows(tests, procedure="bootstrap")["n_arrangements"].sum()), 0)          # 2 animals, 4 sessions: no interval
        self.assertEqual(len(self.results.time_bands), 0)
        said = [n["text"] for n in self.results.notes if n["text"].startswith("Time-resolved")]
        self.assertEqual(len(said), 2)
        self.assertIn("a response over 4 sessions (smallest p 0.125)", said[0])
        self.assertIn("a difference of levels across 2 animals (smallest p 0.5)", said[0])
        self.assertIn("no bootstrap interval from fewer than 6 units", said[1])

    def test_each_cell_holds_its_own(self):
        for label in ("sucrose", "extinction"):
            cell = self.results.cells[label]
            self.assertEqual(set(cell.time_tests["against"]), {"baseline"})
            self.assertEqual(set(cell.time_tests["subject"]), {ALL_ANIMALS, "Rat1", "Rat2"})
        table = self.results.time_tests
        self.assertEqual(set(rows(table, against="baseline")["cell"]), {"sucrose", "extinction"})
        self.assertTrue(rows(table, against="level")["cell"].isna().all())

    def test_the_report(self):
        text = report_text(self.results)
        self.assertIn("TIME-RESOLVED COMPARISONS: where the levels of condition differ", text)
        self.assertEqual(text.count("TIME-RESOLVED: where the response differs"), 2)                   # once per cell
        self.assertIn("4 / 4 sessions", text)
        self.assertIn("(p = 0.0286)", text)
        self.assertIn("The levels of condition were compared in the same way", text)

    def test_a_folder_read_back_says_the_same(self):
        tables = {os.path.splitext(os.path.basename(p))[0]: pd.read_csv(p, encoding="utf-8-sig") for p in glob.glob(os.path.join(self.folder.name, "*.csv"))}
        notes, software = read_group_notes(self.folder.name)
        again = results_from_tables(tables, self.spec.to_dict(), notes, software)
        self.assertEqual(report_text(again), report_text(self.results))
        self.assertEqual(len(again.cells["sucrose"].time_tests), len(self.results.cells["sucrose"].time_tests))


class MoreThanTwoLevels(unittest.TestCase):
    def test_each_pair_pays_for_the_others(self):
        entries = [entry(a, f"/data/{a}-{c}-{s}", condition=c) for a in ("Rat1", "Rat2") for c in ("sucrose", "extinction", "other") for s in range(1, 5)]
        results = group_run.run_group_analysis(spec(entries, compare="condition", time_tests={"cluster": True}), load=loader())
        pair = rows(results.time_tests, against="level", subject="Rat1", marker="lever", level_a="sucrose", level_b="extinction").iloc[0]
        self.assertAlmostEqual(pair["p_smallest"], 3 * 2 / 70)
        self.assertEqual((pair["n_periods"], pair["periods"]), (0, ""))
        found = rows(results.time_clusters, against="level", subject="Rat1", marker="lever", level_a="sucrose", level_b="extinction")
        self.assertAlmostEqual(found["p"].min(), 3 * 2 / 70)
        self.assertFalse(found["significant"].any())
        self.assertIn("multiplied by the 3 pairs", report_text(results))


class SessionsWithoutFactors(unittest.TestCase):
    def test_an_animals_sessions_are_tested_too(self):
        entries = [entry(a, f"/data/{a}-x-{s}") for a in ("Rat1", "Rat2", "Rat3") for s in range(1, 7)]
        results = group_run.run_group_analysis(spec(entries, time_tests=BOTH), load=loader())
        own = rows(results.time_tests, subject="Rat1", procedure="cluster permutation", marker="lever").iloc[0]
        self.assertEqual((own["unit_kind"], own["n_a"], own["p_smallest"], own["n_periods"]), ("session", 6, 2 / 64, 1))
        self.assertEqual(set(results.time_bands["subject"]), {"Rat1", "Rat2", "Rat3"})                # 6 sessions each; 3 animals are too few
        across = rows(results.time_tests, subject=ALL_ANIMALS, procedure="bootstrap")
        self.assertEqual(list(across["n_arrangements"]), [0, 0])


if __name__ == "__main__":
    unittest.main()
