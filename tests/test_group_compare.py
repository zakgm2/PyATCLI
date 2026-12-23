"""Comparing the levels of a factor in a group analysis (sucrose with extinction), within each animal and across animals, and its sessions
(analysis/group/compare.py): the tests themselves against known values and other implementations, and a designed run from end to end."""

import glob
import itertools
import json
import math
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import scipy.stats as st
from statsmodels.stats.anova import AnovaRM

from PyATCLI.analysis import group
from PyATCLI.analysis.group import compare
from PyATCLI.analysis.group import run as group_run
from PyATCLI.analysis.group.rebuild import results_from_tables
from PyATCLI.analysis.group.report import read_group_notes, report_text

from tests.test_group_design import EVENTS, entry, loader, spec, study


class ThePermutationTest(unittest.TestCase):
    def test_four_sessions_against_four_that_do_not_overlap_give_two_in_seventy(self):
        found = compare.permutation_test([5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual((found["p"], found["n_permutations"], found["test"]), (2 / 70, 70, "exact permutation"))
        self.assertEqual(compare.smallest_p(4, 4), 2 / 70)
        self.assertGreater(compare.permutation_test([5.0, 6.0, 7.0, 3.5], [1.0, 2.0, 4.0, 3.0])["p"], 2 / 70)          # they overlap

    def test_it_agrees_with_scipys(self):
        rng = np.random.default_rng(3)
        for _ in range(10):
            a, b = rng.normal(0.8, 1, 5), rng.normal(0, 1, 5)
            theirs = st.permutation_test((a, b), lambda x, y: np.mean(x) - np.mean(y), permutation_type="independent", n_resamples=np.inf)
            self.assertAlmostEqual(compare.permutation_test(a, b)["p"], theirs.pvalue, places=12)

    def test_groups_of_different_sizes_have_one_extreme_arrangement(self):
        self.assertEqual(compare.smallest_p(2, 3), 1 / 10)
        self.assertEqual(compare.permutation_test([10.0, 11.0], [1.0, 2.0, 3.0])["p"], 1 / 10)
        self.assertEqual(compare.smallest_p(1, 1), 1.0)

    def test_too_many_arrangements_are_drawn_at_random(self):
        found = compare.permutation_test(np.arange(12) + 100.0, np.arange(12.0))
        self.assertEqual((found["test"], found["p"]), ("random permutations", 1 / (compare.RANDOM_PERMUTATIONS + 1)))
        self.assertEqual(compare.smallest_p(12, 12), found["p"])


class TheOtherTests(unittest.TestCase):
    def test_sign_flips(self):
        self.assertEqual(compare.sign_flip_test([1.0, 2.0]), 0.5)
        self.assertEqual(compare.smallest_sign_p(2), 0.5)
        self.assertEqual(compare.sign_flip_test([1.0, 2.0, 3.0, 1.5, 2.5, 3.5]), 2 / 64)
        self.assertEqual(compare.sign_flip_test([0.0, 0.0, 0.0]), 1.0)

    def test_a_trend_over_four_sessions(self):
        found = compare.trend_test([1, 2, 3, 4], [4.0, 3.0, 2.0, 1.0])
        self.assertEqual((found["slope"], found["p"], found["p_smallest"]), (-1.0, 2 / 24, 2 / 24))
        self.assertEqual(compare.trend_test([1, 2, 3], [5.0, 5.0, 5.0])["p"], 1.0)

    def test_hedges_g(self):
        self.assertAlmostEqual(compare.hedges_g([1, 2, 3], [4, 5, 6]), -3 * (1 - 3 / 15))
        self.assertTrue(math.isnan(compare.hedges_g([1.0], [2.0, 3.0])))

    def long(self, cube, names):
        rows = []
        for index in np.ndindex(cube.shape):
            rows.append({"subject": index[0], **{n: str(i) for n, i in zip(names, index[1:])}, "y": cube[index]})
        return pd.DataFrame(rows)

    def test_the_anova_agrees_with_statsmodels(self):
        rng = np.random.default_rng(7)
        for shape, names in (((6, 3), ["condition"]), ((7, 3, 2), ["condition", "marker"]), ((2, 2, 2), ["condition", "marker"])):
            cube = rng.normal(0, 1, shape) + rng.normal(0, 2, (shape[0],) + (1,) * (len(shape) - 1))
            theirs = AnovaRM(self.long(cube, names), "y", "subject", within=names).fit().anova_table
            ours = compare.rm_anova(cube, names)
            self.assertEqual(len(ours), len(theirs))
            for row, (_name, their) in zip(ours, theirs.iterrows()):
                self.assertAlmostEqual(row["F"], their["F Value"], places=8)
                self.assertAlmostEqual(row["p"], their["Pr > F"], places=8)
                self.assertEqual((row["df_effect"], row["df_error"]), (their["Num DF"], their["Den DF"]))
                self.assertTrue(1 / row["df_effect"] - 1e-12 <= row["epsilon_gg"] <= 1)
                if row["p"] < 0.1:                                       # (shrinking the degrees of freedom only helps a large p)
                    self.assertGreaterEqual(row["p_gg"], row["p"] - 1e-12)

    def test_with_two_levels_it_is_the_paired_t_test(self):
        a, b = np.array([3.0, 4.5, 5.0, 7.0]), np.array([2.0, 4.0, 3.0, 5.5])
        row, = compare.rm_anova(np.column_stack([a, b]), ["condition"])
        t = st.ttest_rel(a, b)
        self.assertAlmostEqual(row["F"], t.statistic ** 2)
        self.assertAlmostEqual(row["p"], t.pvalue)
        self.assertEqual(row["epsilon_gg"], 1.0)


class ThePlan(unittest.TestCase):
    def test_what_would_be_tested_and_how_small_p_could_get(self):
        plan = group.comparison_plan(study(sessions=4, animals=("Rat1", "Rat2")), "condition")
        self.assertEqual([(r["subject"], r["n_a"], r["n_b"], r["p_smallest"]) for r in plan["within"]], [("Rat1", 4, 4, 2 / 70), ("Rat2", 4, 4, 2 / 70)])
        self.assertEqual([(r["level_a"], r["level_b"], r["n_subjects"], r["p_smallest"]) for r in plan["across"]], [("sucrose", "extinction", 2, 0.5)])
        self.assertEqual(plan["missing"], [])
        json.dumps(plan, allow_nan=False)

    def test_an_animal_without_one_side_is_named(self):
        entries = [entry("a", "1", c="x", r="NaC"), entry("a", "2", c="y", r="NaC"), entry("b", "3", c="x", r="NaC")]
        plan = group.comparison_plan(entries, "c")
        self.assertEqual(len(plan["within"]), 1)
        self.assertEqual(plan["missing"], ["b (NaC) has no recording under y: it is not compared there."])
        self.assertIsNone(plan["across"][0]["p_smallest"])
        self.assertEqual(group.comparison_plan(entries, "r"), {"within": [], "across": [], "missing": []})           # (one level)


class TheSettings(unittest.TestCase):
    def test_what_cannot_be_compared_is_said(self):
        entries = group.assign_sessions(study())
        self.assertEqual(spec(entries, compare="condition").problems(), [])
        self.assertIn("not one of the design's factors (condition)", " ".join(spec(entries, compare="dose").problems()))
        one = [entry("a", "1", c="x"), entry("b", "2", c="x")]
        self.assertIn("has one level only (x)", " ".join(spec(one, compare="c").problems()))

    def test_a_group_that_compares_nothing_is_saved_as_before(self):
        made = spec(group.assign_sessions(study()))
        self.assertNotIn("compare", made.to_dict())
        compared = spec(made.subjects, compare="condition")
        self.assertEqual(group.GroupSpec.from_dict(json.loads(json.dumps(compared.to_dict()))).compare, "condition")


class Run(unittest.TestCase):
    """Two animals, each recorded four times under sucrose and four times under extinction; the lever's responses are bigger under sucrose."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = os.path.join(cls.tmp.name, "G")
        cls.spec = spec(group.assign_sessions(study(sessions=4, animals=("Rat1", "Rat2"))), compare="condition")
        cls.spec.markers, cls.spec.metrics = ["lever"], ["auc"]
        cls.results = group_run.run_group_analysis(cls.spec, out_dir=cls.out, load=loader())
        cls.report = report_text(cls.results)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_animals_sessions_are_compared(self):
        within = self.results.comparisons_within
        self.assertEqual(list(within["subject"]), ["Rat1", "Rat2"])
        self.assertEqual(list(within["n_a"]) + list(within["n_b"]), [4, 4, 4, 4])
        self.assertEqual(list(within["p"]), [2 / 70, 2 / 70])
        self.assertEqual(list(within["p_adjusted"]), [2 / 70, 2 / 70])                                    # one marker, one pair: nothing to correct
        self.assertTrue(within["significant"].all())
        means = self.results.session_means
        rat1 = means[(means["subject"] == "Rat1")]
        self.assertAlmostEqual(within["mean_a"].iloc[0], rat1[rat1["condition"] == "sucrose"]["mean"].mean())
        self.assertGreater(within["difference"].min(), 0)

    def test_across_animals_two_are_not_much(self):
        across, = self.results.comparisons_across.to_dict("records")
        self.assertEqual((across["n_subjects"], across["p_permutation"], across["p_smallest"]), (2, 0.5, 0.5))
        means = self.results.session_means.groupby(["subject", "condition"], sort=False)["mean"].mean()
        a = np.array([means[(s, "sucrose")] for s in ("Rat1", "Rat2")])
        b = np.array([means[(s, "extinction")] for s in ("Rat1", "Rat2")])
        self.assertAlmostEqual(across["p_t"], st.ttest_rel(a, b).pvalue)
        effect, = self.results.anova.to_dict("records")
        self.assertEqual((effect["effect"], effect["df_effect"], effect["df_error"]), ("condition", 1, 1))
        self.assertAlmostEqual(effect["p"], across["p_t"])
        self.assertTrue(math.isfinite(across["p_model"]))

    def test_the_sessions_trend_and_pairs(self):
        trends, pairs = self.results.session_trends, self.results.session_pairs
        self.assertEqual(sorted(trends["cell"].unique()), ["extinction", "sucrose"])
        self.assertEqual(len(trends), 2 * 3)                                                             # two animals and both together, in two cells
        self.assertEqual(len(pairs), 2 * math.comb(4, 2))
        one = self.results.session_means
        own = one[(one["subject"] == "Rat1") & (one["cell"] == "sucrose")].sort_values("session")
        row = trends[(trends["subject"] == "Rat1") & (trends["cell"] == "sucrose")].iloc[0]
        self.assertAlmostEqual(row["slope"], np.polyfit(own["session"], own["mean"], 1)[0])

    def test_the_report_and_the_notes_say_what_was_done_and_what_it_cannot_show(self):
        for words in ("COMPARISONS: condition (sucrose / extinction)", "WITHIN EACH ANIMAL", "ACROSS ANIMALS", "Repeated-measures ANOVA", "SESSIONS:",
                      "were then compared as below", "two-sided permutation test"):
            self.assertIn(words, self.report)
        self.assertNotIn("no comparison between combinations", self.report)
        notes = " ".join(n["text"] for n in self.results.notes)
        self.assertIn("cannot be told apart from condition", notes)
        self.assertIn("very little power where 2 or fewer animals", notes)
        self.assertIn("the levels of condition are compared under COMPARISONS", notes)
        self.assertNotIn("smallest corrected p", notes)

    def test_the_folder_holds_the_tables_and_reads_back_to_the_same_report(self):
        names = {os.path.basename(p) for p in glob.glob(os.path.join(self.out, "*.csv"))}
        self.assertLessEqual({"comparisons_within_animals.csv", "comparisons_across_animals.csv", "repeated_measures_anova.csv", "session_trends.csv",
                              "session_pairs.csv"}, names)
        tables = {os.path.splitext(n)[0]: pd.read_csv(os.path.join(self.out, n), encoding="utf-8-sig", float_precision="round_trip") for n in names}
        notes, software = read_group_notes(self.out)
        back = results_from_tables(tables, self.results.spec.to_dict(), notes=notes, software=software)
        self.assertEqual(report_text(back), self.report)
        self.assertEqual(len(back.cells["sucrose"].session_trends), 0)                                    # (comparisons belong to the whole design)


class WhatElseCanBeAsked(unittest.TestCase):
    def made(self, markers=("lever",), **fields):
        s = spec(group.assign_sessions(study(sessions=4, animals=("Rat1", "Rat2"))), **fields)
        s.markers, s.metrics = list(markers), ["auc"]
        return group_run.run_group_analysis(s, load=loader())

    def test_two_markers_corrected_together_cannot_pass(self):
        results = self.made(("lever", "light"), compare="condition")
        self.assertEqual(len(results.comparisons_within), 4)
        notes = " ".join(n["text"] for n in results.notes)
        self.assertIn("the smallest corrected p is 0.0571: none can pass 0.05", notes)
        self.assertEqual(set(results.anova["effect"]), {"condition", "marker", "condition x marker"})

    def test_without_a_factor_to_compare_only_the_sessions_are(self):
        results = self.made()
        self.assertEqual((len(results.comparisons_within), len(results.comparisons_across), len(results.anova)), (0, 0, 0))
        self.assertGreater(len(results.session_trends), 0)
        self.assertNotIn("COMPARISONS", report_text(results))

    def test_sessions_without_factors(self):
        entries = [entry(a, f"/data/{a}-x-{s}") for a in ("Rat1", "Rat2") for s in (1, 2, 3)]
        s = spec(group.assign_sessions(entries))
        results = group_run.run_group_analysis(s, load=loader())
        self.assertNotIn("cell", results.session_trends.columns)
        self.assertIn("SESSIONS:", report_text(results))

    def test_a_plain_group_gets_nothing_new(self):
        s = spec([entry("Rat1", "/data/a"), entry("Rat2", "/data/b")])
        results = group_run.run_group_analysis(s, load=loader())
        for name in compare.COMPARISON_FRAMES:
            self.assertEqual(len(getattr(results, name)), 0, name)
        self.assertNotIn("SESSIONS", report_text(results))
        self.assertNotIn("compare", s.to_dict())


if __name__ == "__main__":
    unittest.main()
