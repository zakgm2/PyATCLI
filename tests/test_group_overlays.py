"""What a designed group's figures are drawn from, and the traces as matrices (analysis/group/overlays.py)."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

import PyATCLI as pl
from PyATCLI.analysis import group
from PyATCLI.analysis.group import run as group_run
from PyATCLI.analysis.group.rebuild import results_from_tables
from PyATCLI.analysis.group.report import ANIMAL_MATRIX_FILENAME, RECORDING_MATRIX_FILENAME, TABLE_FILES, read_group_notes
from PyATCLI.analysis.group.trials import extract_group_trials

from tests.test_group_design import MARKERS, entry, loader, spec, study


def read_folder(folder):
    """The tables of a group's folder, by name, as results_from_tables takes them."""
    return {name: pd.read_csv(os.path.join(folder, filename), encoding="utf-8-sig", float_precision="round_trip")
            for name, filename in TABLE_FILES.items() if os.path.isfile(os.path.join(folder, filename))}


def trace_of(table, **where):
    rows = table
    for column, value in where.items():
        rows = rows[rows[column] == value]
    return rows.sort_values("time")["value"].to_numpy(float)


class AComparedDesign(unittest.TestCase):
    """Three animals, each recorded twice under sucrose and twice under extinction."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = cls._tmp.name
        cls.spec = spec(study(sessions=2), compare="condition")
        cls.results = group_run.run_group_analysis(cls.spec, out_dir=cls.out, load=loader())

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def own_trace(self, folder, marker):
        """A recording's mean trace worked out from that recording alone."""
        data = loader()(folder, "ols", {}, None)
        return extract_group_trials(data["x"], data["y"], data["groups"], self.results.spec, subject="s", recording=folder)["traces"][marker]["mean"]

    def test_every_recording_has_its_mean_trace(self):
        table = self.results.session_traces
        self.assertEqual(len(table.groupby(["cell", "subject", "session", "marker"])), 3 * 2 * 2 * len(MARKERS))
        got = trace_of(table, subject="Rat2", condition="extinction", session=2, marker="lever")
        np.testing.assert_allclose(got, self.own_trace("/data/Rat2-extinction-2", "lever"), rtol=1e-12)

    def test_an_animals_trace_in_a_level_is_the_mean_of_its_sessions_each_counting_once(self):
        table = self.results.comparison_traces
        sessions = np.vstack([self.own_trace(f"/data/Rat1-sucrose-{k}", "lever") for k in (1, 2)])
        rows = table[(table["subject"] == "Rat1") & (table["level"] == "sucrose") & (table["marker"] == "lever")].sort_values("time")
        np.testing.assert_allclose(rows["value"], sessions.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(rows["sem"], sessions.std(axis=0, ddof=1) / np.sqrt(2), rtol=1e-12)
        self.assertEqual(set(rows["n"]), {2})
        self.assertEqual(set(rows["stratum"]), {pl.ALL_STRATUM})

    def test_the_animals_together_are_the_mean_of_their_traces_with_the_error_over_animals(self):
        table = self.results.comparison_traces
        animals = np.vstack([trace_of(table, subject=a, level="extinction", marker="light") for a in ("Rat1", "Rat2", "Rat3")])
        rows = table[(table["subject"] == pl.ALL_ANIMALS) & (table["level"] == "extinction") & (table["marker"] == "light")].sort_values("time")
        np.testing.assert_allclose(rows["value"], animals.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(rows["sem"], animals.std(axis=0, ddof=1) / np.sqrt(3), rtol=1e-12)
        self.assertEqual(set(rows["n"]), {3})

    def test_the_points_carry_each_animals_level_mean_the_one_the_tests_use(self):
        points = pl.comparison_points(self.results)
        self.assertEqual(len(points), 3 * 2 * 2 * len(MARKERS) * len(self.spec.metrics))
        one = points[(points["marker"] == "lever") & (points["measure"] == "auc") & (points["level"] == "sucrose")]
        for _subject, rows in one.groupby("subject"):
            np.testing.assert_allclose(rows["level_mean"], rows["mean"].mean(), rtol=1e-12)
        across = self.results.comparisons_across
        row = across[(across["marker"] == "lever") & (across["measure"] == "auc")].iloc[0]
        level = "sucrose" if row["level_a"] == "sucrose" else "extinction"
        mine = points[(points["marker"] == "lever") & (points["measure"] == "auc") & (points["level"] == level)]
        self.assertAlmostEqual(mine.groupby("subject")["level_mean"].first().mean(), row["mean_a"], places=12)

    def test_the_matrices_have_a_row_per_animal_and_recording_and_a_column_per_time(self):
        animals, recordings = pl.animal_matrix(self.results), pl.recording_matrix(self.results)
        grid = self.results.trace_grid
        self.assertEqual(len(animals), 2 * 3 * len(MARKERS))                              # cells x animals x markers
        self.assertEqual(len(recordings), 3 * 2 * 2 * len(MARKERS))
        self.assertEqual(list(animals.columns[:5]), ["cell", "condition", "marker", "subject", "n_trials"])
        self.assertEqual(list(animals.columns[5:]), [f"{t:.10g}" for t in grid])
        row = animals[(animals["cell"] == "sucrose") & (animals["subject"] == "Rat3") & (animals["marker"] == "lever")]
        np.testing.assert_allclose(row.iloc[0, 5:].to_numpy(float), self.results.cells["sucrose"].traces["Rat3"]["lever"]["mean"], rtol=1e-12)
        columns = [c for c in recordings.columns if c not in animals.columns[5:]]
        self.assertEqual(columns, ["cell", "condition", "subject", "session", "marker", "n_trials"])

    def test_they_are_written_beside_the_tables_and_read_back(self):
        for name in ("session_traces.csv", "comparison_traces.csv", ANIMAL_MATRIX_FILENAME, RECORDING_MATRIX_FILENAME):
            self.assertTrue(os.path.isfile(os.path.join(self.out, name)), name)
            self.assertIn(os.path.join(self.out, name), self.results.files)
        notes, software = read_group_notes(self.out)
        back = results_from_tables(read_folder(self.out), self.results.spec.to_dict(), notes=notes, software=software)
        for name in ("session_traces", "comparison_traces"):
            ours = getattr(self.results, name).reset_index(drop=True)
            pd.testing.assert_frame_equal(getattr(back, name)[ours.columns].reset_index(drop=True), ours, check_dtype=False, rtol=1e-12)
        pd.testing.assert_frame_equal(pl.comparison_points(back), pl.comparison_points(self.results), check_dtype=False, rtol=1e-12)
        pd.testing.assert_frame_equal(pl.animal_matrix(back), pl.animal_matrix(self.results), check_dtype=False, rtol=1e-12)
        self.assertEqual({len(cell.session_traces) for cell in back.cells.values()}, {0})            # (the whole design's, not a cell's)
        written = pd.read_csv(os.path.join(self.out, ANIMAL_MATRIX_FILENAME), encoding="utf-8-sig", float_precision="round_trip")
        pd.testing.assert_frame_equal(written, pl.animal_matrix(self.results), check_dtype=False, rtol=1e-12)


class TwoRegions(unittest.TestCase):
    def test_each_animal_is_set_beside_the_others_of_its_own_region_only(self):
        entries = [entry(a, f"/data/{a}-{c}-{k}", condition=c, region=r) for a, r in (("Rat1", "mPFC"), ("Rat2", "NaC"))
                   for c in ("sucrose", "extinction") for k in (1, 2)]
        results = group_run.run_group_analysis(spec(entries, compare="condition"), load=loader())
        table = results.comparison_traces
        self.assertEqual(sorted(table["stratum"].unique()), ["NaC", "mPFC"])
        together = table[table["subject"] == pl.ALL_ANIMALS]
        self.assertEqual(set(together["n"]), {1})                                           # one animal in each region
        self.assertTrue(together["sem"].isna().all())
        self.assertEqual(set(table[table["stratum"] == "mPFC"]["subject"]), {"Rat1", pl.ALL_ANIMALS})
        self.assertEqual(len(pl.animal_matrix(results)), 4 * len(MARKERS))                  # cells (condition x region) with their one animal


class WithoutAComparison(unittest.TestCase):
    def test_sessions_without_factors_have_their_traces_and_nothing_to_compare(self):
        entries = [entry(a, f"/data/{a}-x-{k}", session=k) for a in ("Rat1", "Rat2", "Rat3") for k in (1, 2)]
        results = group_run.run_group_analysis(spec(entries), load=loader())
        self.assertEqual(list(results.session_traces.columns), ["subject", "session", "marker", "n_trials", "time", "value"])
        self.assertEqual(len(results.comparison_traces), 0)
        self.assertEqual(len(pl.comparison_points(results)), 0)
        self.assertEqual(len(pl.recording_matrix(results)), 6 * len(MARKERS))
        self.assertEqual(len(pl.animal_matrix(results)), 3 * len(MARKERS))

    def test_a_plain_group_has_only_its_animals_matrix(self):
        entries = [entry(a, f"/data/{a}-x-1") for a in ("Rat1", "Rat2", "Rat3")]
        with tempfile.TemporaryDirectory() as out:
            results = group_run.run_group_analysis(spec(entries), out_dir=out, load=loader())
            names = os.listdir(out)
        self.assertIn(ANIMAL_MATRIX_FILENAME, names)
        for name in (RECORDING_MATRIX_FILENAME, "session_traces.csv", "comparison_traces.csv"):
            self.assertNotIn(name, names)
        self.assertEqual(len(results.session_traces), 0)
        matrix = pl.animal_matrix(results)
        self.assertEqual(list(matrix.columns[:3]), ["marker", "subject", "n_trials"])
        np.testing.assert_allclose(matrix[(matrix["marker"] == "lever") & (matrix["subject"] == "Rat1")].iloc[0, 3:].to_numpy(float),
                                   results.traces["Rat1"]["lever"]["mean"], rtol=1e-12)

    def test_a_recording_without_a_marker_has_no_trace_of_it(self):
        entries = [entry(a, f"/data/{a}-x-{k}", session=k) for a in ("Rat1", "Rat2") for k in (1, 2)]
        stands_in = loader()

        def load(folder, *args, **kw):
            data = stands_in(folder, *args, **kw)
            if folder.endswith("Rat2-x-2"):
                data["groups"] = {"lever": data["groups"]["lever"]}
            return data

        results = group_run.run_group_analysis(spec(entries), load=load)
        table = results.session_traces
        self.assertEqual(set(table[(table["subject"] == "Rat2") & (table["session"] == 2)]["marker"]), {"lever"})
        self.assertEqual(len(pl.recording_matrix(results)), 4 * len(MARKERS) - 1)


if __name__ == "__main__":
    unittest.main()
