"""A group analysis with a design: animals recorded several times, under named factors (analysis/group/design.py)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pandas as pd

import PyATCLI as pl
from PyATCLI.analysis import group
from PyATCLI.analysis.group import run as group_run
from PyATCLI.analysis.group.rebuild import results_from_tables
from PyATCLI.analysis.group.report import report_text, trace_frame


def entry(subject, folder, session=None, **factors):
    out = {"subject": subject, "folder": folder}
    if factors:
        out["factors"] = factors
    if session is not None:
        out["session"] = session
    return out


def study(sessions=2, animals=("Rat1", "Rat2", "Rat3")):
    """Animals recorded `sessions` times under sucrose and under extinction."""
    return [entry(a, f"/data/{a}-{condition}-{s}", condition=condition) for a in animals for condition in ("sucrose", "extinction")
            for s in range(1, sessions + 1)]


MARKERS = ["lever", "light"]
EVENTS = {"lever": [20.0, 60.0, 100.0, 140.0], "light": [40.0, 80.0, 120.0, 160.0]}


def loader(seen=None):
    """Stands in for load_group_recording: a recording whose responses to the lever are bigger under sucrose, and which differs a little by folder."""
    def load(folder, regression_method, store_labels, progress, **extra):
        if seen is not None:
            seen.append(folder)
        name = os.path.basename(folder)
        rng = np.random.default_rng(sum(map(ord, name)))
        x = np.arange(0, 200, 0.05)
        y = rng.normal(0, 0.05, len(x))
        size = {"sucrose": 2.0, "extinction": 0.5}.get(name.split("-")[1] if "-" in name else "", 1.0)
        for marker, times in EVENTS.items():
            for t in times:
                after = (x >= t) & (x < t + 5)
                y[after] += (size if marker == "lever" else 0.3) * (1 + rng.normal(0, 0.1))
        return {"x": x, "y": y, "fs": 20.0, "groups": dict(EVENTS), "n_splices": 0, "warnings": []}
    return load


def spec(entries, **fields):
    return group.GroupSpec(group_name="Study", subjects=entries, markers=list(MARKERS), pre=5, post=10, baseline=(-5, -1), response=(0, 5),
                           metrics=["auc", "mean"], smooth_seconds=0, **fields)


class DesignRules(unittest.TestCase):
    def test_factors_cells_and_levels_keep_the_order_they_appear_in(self):
        entries = [entry("a", "1", condition="sucrose", region="NaC"), entry("a", "2", condition="extinction", region="NaC"),
                   entry("b", "3", condition="sucrose", region="mPFC")]
        self.assertEqual(group.factor_names(entries), ["condition", "region"])
        self.assertEqual(group.factor_levels(entries), {"condition": ["sucrose", "extinction"], "region": ["NaC", "mPFC"]})
        self.assertEqual(list(group.cells(entries)), ["sucrose, NaC", "extinction, NaC", "sucrose, mPFC"])

    def test_a_plain_group_is_not_designed(self):
        self.assertFalse(group.is_designed([entry("a", "1"), entry("b", "2")]))
        self.assertTrue(group.is_designed([entry("a", "1"), entry("a", "2")]))
        self.assertTrue(group.is_designed([entry("a", "1", condition="x"), entry("b", "2", condition="x")]))

    def test_sessions_are_numbered_by_start_time_within_a_subject_and_cell(self):
        entries = [entry("a", "late", condition="x"), entry("a", "early", condition="x"), entry("a", "other", condition="y")]
        out = group.assign_sessions(entries, {"late": "2026-01-02T10:00:00", "early": "2026-01-01T10:00:00", "other": "2025-01-01T00:00:00"})
        self.assertEqual([e["session"] for e in out], [2, 1, 1])
        self.assertNotIn("session", entries[0])                      # (copies: what was given is left alone)

    def test_given_sessions_are_kept_and_the_rest_fill_the_gaps(self):
        out = group.assign_sessions([entry("a", "1", session=2), entry("a", "2"), entry("a", "3")])
        self.assertEqual([e["session"] for e in out], [2, 1, 3])

    def test_recording_labels(self):
        self.assertEqual(group.recording_labels([entry("a", "1"), entry("b", "2")]), ["a", "b"])
        labels = group.recording_labels([entry("a", "1", session=1, c="x"), entry("a", "2", session=2, c="x"), entry("b", "3", c="y")])
        self.assertEqual(labels, ["a (x, session 1)", "a (x, session 2)", "b"])
        self.assertEqual(group.recording_labels([entry("a", "1"), entry("a", "2")]), ["a #1", "a #2"])

    def problems(self, entries):
        return " ".join(group.design_problems(entries))

    def test_what_makes_a_design_unusable(self):
        self.assertEqual(self.problems([entry("a", "1", c="x"), entry("a", "2", c="x"), entry("b", "3", c="x")]), "")
        self.assertIn("needs a name", self.problems([entry(" ", "1"), entry("b", "2")]))
        self.assertIn("only be in the group once", self.problems([entry("a", "1"), entry("b", "1")]))
        self.assertIn("Subject names must be unique (repeated: a)", self.problems([entry("a", "1"), entry("a", "2")]))
        self.assertIn("cannot be a factor's name", self.problems([entry("a", "1", session_=1, marker="x"), entry("b", "2", marker="x")]))
        self.assertIn("has no region", self.problems([entry("a", "1", c="x", region="NaC"), entry("b", "2", c="x")]))
        self.assertIn("whole number from 1", self.problems([entry("a", "1", session=0), entry("b", "2")]))
        self.assertIn("2 recordings numbered session 1", self.problems([entry("a", "1", session=1), entry("a", "2", session=1)]))

    def test_the_same_session_number_in_two_cells_is_fine(self):
        self.assertEqual(self.problems([entry("a", "1", session=1, c="x"), entry("a", "2", session=1, c="y"), entry("b", "3", session=1, c="x")]), "")

    def test_a_group_needs_two_animals(self):
        problems = " ".join(spec([entry("a", "1", c="x"), entry("a", "2", c="y")]).problems())
        self.assertIn("at least two animals", problems)

    def test_settings_survive_a_round_trip(self):
        made = spec(group.assign_sessions(study()))
        back = group.GroupSpec.from_dict(json.loads(json.dumps(made.to_dict())))
        self.assertEqual(back.subjects, made.subjects)
        self.assertEqual(back.problems(), [])


class DesignFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, text, name="design.csv"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            f.write(text)
        return path

    def test_reading_a_design(self):
        path = self.write("Folder,Subject,condition,Session,region\nrec1,Rat1,sucrose,2,NaC\nrec2,Rat1,extinction,,NaC\n\n")
        first, second = group.read_design(path)
        self.assertEqual(first["folder"], os.path.normpath(os.path.join(self.tmp.name, "rec1")))
        self.assertEqual(first["factors"], {"condition": "sucrose", "region": "NaC"})
        self.assertEqual((first["subject"], first["session"], second["session"]), ("Rat1", 2, None))

    def test_written_and_read_back(self):
        entries = group.assign_sessions([entry("Rat1", os.path.join(self.tmp.name, "a"), condition="sucrose"),
                                         entry("Rat2", os.path.join(self.tmp.name, "b"), condition="extinction")])
        back = group.read_design(group.write_design(os.path.join(self.tmp.name, "d.csv"), entries))
        self.assertEqual(back, entries)

    def test_a_file_that_is_not_a_design_says_why(self):
        for text, words in (("a,b\n1,2\n", "needs the columns folder and subject"), ("folder,subject\n", "lists no recordings"),
                            ("folder,subject\n,Rat1\n", "line 2: no folder"), ("folder,subject,session\nx,Rat1,two\n", "not a whole number"),
                            ("folder,subject,session\nx,Rat1,1.5\n", "not a whole number"), ("folder,subject,session\nx,Rat1,inf\n", "not a whole number")):
            with self.assertRaisesRegex(ValueError, words):
                group.read_design(self.write(text))

    def test_matching_a_design_to_folders(self):
        entries = [entry("Rat1", "D:/old/place/rec1"), entry("Rat2", os.path.join(self.tmp.name, "rec2")), entry("Rat3", "D:/x/elsewhere")]
        folders = [os.path.join(self.tmp.name, "rec1"), os.path.join(self.tmp.name, "rec2")]
        matched, unused = group.match_design(entries, folders)
        self.assertEqual([matched[f]["subject"] for f in folders], ["Rat1", "Rat2"])
        self.assertEqual([e["subject"] for e in unused], ["Rat3"])


class DesignSummary(unittest.TestCase):
    def scans(self, entries):
        return [dict(e, groups=dict(EVENTS), t_range=(0.0, 200.0)) for e in entries]

    def test_trials_are_counted_per_recording_and_animals_per_cell(self):
        entries = group.assign_sessions(study(animals=("Rat1", "Rat2")))
        summary = group.design_summary(self.scans(entries), MARKERS, 5, 10)
        self.assertEqual((summary["n_subjects"], summary["n_recordings"], len(summary["cells"])), (2, 8, 8))
        self.assertEqual(summary["design_cells"]["sucrose"], {"subjects": ["Rat1", "Rat2"], "recordings": 4})
        self.assertEqual(summary["markers"]["lever"]["subjects_with_trials"], 2)
        said = " ".join(w["text"] for w in summary["warnings"])
        self.assertIn("Few subjects (sucrose: 2; extinction: 2)", said)

    def test_a_cell_of_one_animal_is_said_to_be_descriptive(self):
        entries = [entry("a", "1", c="x"), entry("b", "2", c="x"), entry("a", "3", c="y")]
        said = " ".join(w["text"] for w in group.design_summary(self.scans(entries), MARKERS, 5, 10)["warnings"])
        self.assertIn("Only one subject in y", said)

    def test_marker_index_adds_up_a_subjects_recordings(self):
        index = group.marker_index(self.scans([entry("a", "1"), entry("a", "2")]))
        self.assertEqual(index["lever"], {"recordings": 2, "events": 8, "per_subject": {"a": 8}})


class SessionsAlone(unittest.TestCase):
    """Animals recorded several times, no factors: one analysis, each animal's sessions put together."""

    @classmethod
    def setUpClass(cls):
        cls.entries = [entry(a, f"/data/{a}-x-{s}") for a in ("Rat1", "Rat2", "Rat3") for s in (1, 2)]
        cls.results = group_run.run_group_analysis(spec(cls.entries), load=loader())

    def test_the_subjects_are_the_animals(self):
        r = self.results
        self.assertEqual(sorted(r.subject_means["subject"].unique()), ["Rat1", "Rat2", "Rat3"])
        self.assertEqual(int(r.models["n_subjects"].dropna().iloc[0]), 3)
        self.assertEqual(r.cells, {})

    def test_a_subject_mean_is_over_all_its_trials(self):
        trials = self.results.trials
        own = trials[(trials["subject"] == "Rat1") & (trials["marker"] == "lever")]
        self.assertEqual(len(own), 8)
        mean = self.results.subject_means.query("subject == 'Rat1' and marker == 'lever' and measure == 'auc'")["mean"].iloc[0]
        self.assertAlmostEqual(mean, own["auc"].mean(), places=12)

    def test_the_sessions_are_numbered_and_kept_apart_in_their_own_table(self):
        self.assertEqual([s["session"] for s in self.results.spec.subjects], [1, 2] * 3)
        table = self.results.session_means.query("subject == 'Rat1' and marker == 'lever' and measure == 'auc'")
        self.assertEqual(list(table["session"]), [1, 2])
        self.assertEqual(list(table["n"]), [4, 4])

    def test_a_subjects_mean_trace_weighs_each_trial_once(self):
        alone = [group_run.run_group_analysis(spec([e, entry("other", "/data/other")]), load=loader()).traces["Rat1"]["lever"]
                 for e in self.entries[:2]]
        pooled = self.results.traces["Rat1"]["lever"]
        self.assertEqual(pooled["n"], alone[0]["n"] + alone[1]["n"])
        expected = (alone[0]["n"] * alone[0]["mean"] + alone[1]["n"] * alone[1]["mean"]) / pooled["n"]
        np.testing.assert_allclose(pooled["mean"], expected, rtol=1e-12)

    def test_the_report_says_the_sessions_were_pooled(self):
        text = report_text(self.results)
        self.assertIn("Subjects (3): Rat1, Rat2, Rat3", text)
        self.assertIn("Sessions per subject: Rat1 2, Rat2 2, Rat3 2", text)
        self.assertIn("6 photometry recordings from 3 subjects", text)
        self.assertIn("trials were pooled", text)


class Factors(unittest.TestCase):
    """The same animals under two conditions: each condition on its own, nothing pooled across them."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = os.path.join(cls.tmp.name, "out")
        cls.entries = study()
        cls.results = group_run.run_group_analysis(spec(cls.entries), out_dir=cls.out, load=loader())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_cell_is_the_analysis_of_its_recordings_alone(self):
        for condition in ("sucrose", "extinction"):
            own = group.assign_sessions([e for e in self.entries if e["factors"]["condition"] == condition])
            alone = group_run.run_group_analysis(spec(own), load=loader())
            cell = self.results.cells[condition]
            # (alone it still has a factor with one level, so it is itself one cell)
            alone = alone.cells[condition]
            pd.testing.assert_frame_equal(cell.pairwise, alone.pairwise)
            pd.testing.assert_frame_equal(cell.subject_means, alone.subject_means)

    def test_the_conditions_are_not_pooled(self):
        means = self.results.subject_means.query("subject == 'Rat1' and marker == 'lever' and measure == 'mean'").set_index("cell")["mean"]
        self.assertGreater(means["sucrose"], 1.5)
        self.assertLess(means["extinction"], 1.0)

    def test_joined_tables_say_which_cell_each_row_is(self):
        for name, table in self.results.frames().items():
            if len(table):
                self.assertIn("cell", table.columns, name)
                self.assertIn("condition", table.columns, name)
        self.assertEqual(list(self.results.cells), ["sucrose", "extinction"])
        traces = trace_frame(self.results)
        self.assertEqual(list(traces.columns)[:2], ["cell", "condition"])
        self.assertEqual(sorted(traces["cell"].unique()), ["extinction", "sucrose"])

    def test_the_folder_holds_the_design_and_reads_back(self):
        names = set(os.listdir(self.out))
        for name in ("design.csv", "session_means.csv", "posthoc_pairwise_comparisons.csv", "mean_traces.csv", "analysis_report.txt"):
            self.assertIn(name, names)
        self.assertEqual(len(group.read_design(os.path.join(self.out, "design.csv"))), len(self.entries))
        tables = {os.path.splitext(n)[0]: pd.read_csv(os.path.join(self.out, n), encoding="utf-8-sig", float_precision="round_trip")
                  for n in names if n.endswith(".csv") and n != "design.csv"}
        from PyATCLI.analysis.group.report import read_group_notes
        notes, software = read_group_notes(self.out)
        back = results_from_tables(tables, self.results.spec.to_dict(), notes=notes, software=software)
        self.assertEqual(list(back.cells), list(self.results.cells))
        for label, cell in back.cells.items():
            original = self.results.cells[label]
            for subject, by_marker in original.traces.items():
                np.testing.assert_allclose(cell.traces[subject]["lever"]["mean"], by_marker["lever"]["mean"], rtol=1e-12)
            self.assertEqual([n["text"] for n in cell.notes], [n["text"] for n in original.notes])
        written = report_text(self.results)
        again = report_text(back)
        self.assertEqual(again.split("RESULTS")[1].split("NOTES")[0], written.split("RESULTS")[1].split("NOTES")[0])

    def test_read_back_without_the_settings(self):
        tables = {"subject_means": self.results.subject_means, "mean_traces": trace_frame(self.results), "trials": self.results.trials}
        back = results_from_tables(tables)
        self.assertEqual(sorted(back.cells), ["extinction", "sucrose"])
        self.assertEqual(back.cells["sucrose"].spec.markers, MARKERS)

    def test_the_report(self):
        text = report_text(self.results)
        self.assertIn("Factors: condition (sucrose, extinction)", text)
        self.assertIn("CELL 1 OF 2: sucrose", text)
        self.assertIn("CELL 2 OF 2: extinction", text)
        self.assertIn("no comparison between combinations was made", text)
        self.assertIn(group_run.ACROSS_CELLS_NOTE, text)

    def test_a_cell_with_one_animal_is_described_not_tested(self):
        entries = study(sessions=1, animals=("Rat1", "Rat2")) + [entry("Rat3", "/data/Rat3-probe-1", condition="probe")]
        results = group_run.run_group_analysis(spec(entries), load=loader())
        probe = results.cells["probe"]
        self.assertEqual(set(probe.models["status"]), {"not fitted"})
        self.assertEqual(len(probe.pairwise), 0)
        self.assertGreater(len(probe.subject_means), 0)
        self.assertEqual([n["text"] for n in probe.notes],
                         ["Only one subject: nothing can be tested, so no model was fitted; the numbers are descriptive."])
        report_text(results)

    def test_every_recording_is_loaded_once(self):
        seen = []
        group_run.run_group_analysis(spec(study()), load=loader(seen))
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(seen), 12)


class PlainGroupsAreUnchanged(unittest.TestCase):
    def test_no_new_columns_tables_or_files(self):
        entries = [entry(a, f"/data/{a}-x-1") for a in ("Rat1", "Rat2", "Rat3")]
        with tempfile.TemporaryDirectory() as out:
            results = group_run.run_group_analysis(spec(entries), out_dir=out, load=loader())
            self.assertNotIn("design.csv", os.listdir(out))
            self.assertNotIn("session_means.csv", os.listdir(out))
        self.assertEqual(results.spec.subjects, entries)
        self.assertNotIn("session", results.trials.columns)
        self.assertEqual(len(results.session_means), 0)
        self.assertNotIn("Recordings:", report_text(results))
        self.assertIn("Photometry recordings from 3 subjects", report_text(results))


class Exported(unittest.TestCase):
    def test_the_package_names(self):
        for name in ("read_design", "write_design", "design_problems", "assign_sessions", "match_design", "recording_labels", "is_designed",
                     "factor_names", "factor_levels", "cell_label", "design_table"):
            self.assertTrue(callable(getattr(pl, name)), name)


if __name__ == "__main__":
    unittest.main()
