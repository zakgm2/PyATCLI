"""The analyses registry (analyses.py): each analysis, run from a recording and a parameter dict, gives exactly what
the library calls the app's dialogs make give, in tables laid out like the app's CSV exports; parameters are checked
and defaults filled in; what an analysis looked up is recorded so a record is self-sufficient."""

import unittest
from unittest import mock

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal

import PyATCLI as pl
from PyATCLI import analyses as A
from PyATCLI.analysis.zscore_peth import _baseline_mean_std
from PyATCLI.analysis import (
    compute_auc_from_trace, compute_auc_matrix, compute_auc_window, compute_event_zscore_peth, compute_fft_slice,
    compute_group_stats, compute_peri_event_from_trace, compute_peri_event_matrix, find_fft_peaks, find_peak_near_events,
    find_significant_peaks, fit_model_to_segment, get_zscore_slice, shuffle_null_near_events, smooth_signal,
)

EVENTS = [40.0, 90.0, 140.0, 200.0, 250.0]


def phase_marker(t, phase, store="L1P"):
    return {"time": float(t), "label": store, "color": "black", "store": store, "phase": phase}


def make_cache(n=30_000, fs=100.0, seed=0):
    """A TDT-shaped recording: a decaying response after each L1P onset, a note at 120 s, two signals."""
    rng = np.random.default_rng(seed)
    x = np.arange(n) / fs
    y = 0.01 * rng.standard_normal(n)
    for e in EVENTS:
        d = x - e
        y = y + np.where(d >= 0, 1.5 * np.exp(-np.clip(d, 0, None) / 2.0), 0.0)
    return {
        "source": "TDT", "source_path": "C:/x/Rec", "store": "Rec", "x": x, "fs": fs, "raw": y, "corr": y,
        "detected_markers": [phase_marker(e, "high") for e in EVENTS] + [phase_marker(e + 0.5, "low") for e in EVENTS],
        "markers": [{"time": 120.0, "label": "MyNote", "color": "green", "fontsize": 8}],
        "signals": {"normalized": {"label": "Normalized (dF/F)", "y": y},
                    "main_driver": {"label": "Main Driver (x465A)", "y": 2 * y + 10}},
    }


class TestParameters(unittest.TestCase):
    def test_defaults_are_filled_in(self):
        p = A.normalize_parameters("zscore_window", {"center_s": 100})
        self.assertEqual(p, {"center_s": 100.0, "pre_s": 15.0, "post_s": 15.0, "signal": "normalized"})

    def test_a_missing_required_parameter_is_named(self):
        with self.assertRaisesRegex(A.ParameterError, "center_s is required"):
            A.normalize_parameters("zscore_window", {})

    def test_an_unknown_parameter_lists_the_valid_ones(self):
        with self.assertRaisesRegex(A.ParameterError, r"unknown parameter\(s\) center.*valid: center_s"):
            A.normalize_parameters("zscore_window", {"center": 5})

    def test_an_unknown_analysis_lists_the_analyses(self):
        with self.assertRaisesRegex(A.ParameterError, "Unknown analysis 'nope'.*event_peth"):
            A.normalize_parameters("nope")

    def test_values_are_coerced_or_refused_naming_the_parameter(self):
        self.assertEqual(A.normalize_parameters("zscore_window", {"center_s": "12.5"})["center_s"], 12.5)
        for bad in ("abc", float("nan"), float("inf"), None):
            if bad is None:
                continue
            with self.subTest(bad), self.assertRaisesRegex(A.ParameterError, "center_s"):
                A.normalize_parameters("zscore_window", {"center_s": bad})

    def test_lists_come_from_a_list_or_a_comma_separated_string(self):
        self.assertEqual(A.normalize_parameters("event_peth", {"event": "x", "selected_trials": "1, 3 5"})["selected_trials"], [1, 3, 5])
        self.assertEqual(A.normalize_parameters("event_peth", {"event": "x", "event_times": [1, 2.5]})["event_times"], [1.0, 2.5])
        self.assertEqual(A.normalize_parameters("event_peth", {"event": "x", "event_times": "1.5,2.5"})["event_times"], [1.5, 2.5])

    def test_fill_legacy_sets_what_a_record_from_before_a_parameter_meant(self):
        self.assertEqual(A.fill_legacy("peak_finder", {"scope": "whole"}), {"scope": "whole", "start_buffer_s": 0.0, "n_shuffles": 0})
        both = {"scope": "whole", "start_buffer_s": 3.0, "n_shuffles": 7}
        self.assertEqual(A.fill_legacy("peak_finder", both), both)
        self.assertEqual(A.fill_legacy("zscore_window", {"center_s": 1.0}), {"center_s": 1.0})        # parameters that always existed
        self.assertEqual(A.fill_legacy("not_an_analysis", {"a": 1}), {"a": 1})

    def test_booleans_accept_words(self):
        for text, want in (("true", True), ("yes", True), ("0", False), ("off", False)):
            self.assertIs(A.normalize_parameters("peak_finder", {"include_troughs": text})["include_troughs"], want)
        with self.assertRaises(A.ParameterError):
            A.normalize_parameters("peak_finder", {"include_troughs": "maybe"})

    def test_a_choice_must_be_one_of_its_choices(self):
        with self.assertRaisesRegex(A.ParameterError, "scope.*whole"):
            A.normalize_parameters("peak_finder", {"scope": "everywhere"})

    def test_a_whole_number_parameter_refuses_a_fraction(self):
        with self.assertRaisesRegex(A.ParameterError, "not a whole number"):
            A._coerce(A.Param("n", "int"), 1.5)
        self.assertEqual(A._coerce(A.Param("n", "int"), 2.0), 2)

    def test_kinds_and_their_descriptions(self):
        self.assertEqual(A.kinds(), ("zscore_window", "auc_window", "fft_window", "curve_fit", "event_peth", "event_compare", "peak_finder",
                                     "event_intervals", "process", "recording_overview"))
        info = A.describe_kinds()
        self.assertEqual(set(info), set(A.kinds()))
        for kind, d in info.items():
            self.assertTrue(d["summary"], kind)
            self.assertTrue(all(p["doc"] for p in d["parameters"]), kind)
        names = [p["name"] for p in info["event_peth"]["parameters"]]
        self.assertEqual(names, ["event", "pre_s", "post_s", "bin_s", "selected_trials", "event_times",
                                 "time_cluster", "time_bootstrap", "time_alpha", "time_cluster_p", "time_permutations", "time_resamples",
                                 "time_consecutive_s", "time_seed", "events"])
        self.assertTrue(next(p for p in info["event_peth"]["parameters"] if p["name"] == "event")["required"])
        self.assertEqual([p["name"] for p in info["event_compare"]["parameters"]], ["events", "event_groups", "single_times", "pre_s", "post_s", "bin_s"])
        self.assertEqual(list(info["event_compare"]["tables"]), ["traces", "summary"])

    def test_names_are_a_list_or_one_name_and_are_never_split_on_commas(self):
        names = A.Param("events", "strs")
        self.assertEqual(A._coerce(names, ["a, b", "c"]), ["a, b", "c"])
        self.assertEqual(A._coerce(names, "a, b"), ["a, b"])                          # a note's text can hold a comma
        self.assertEqual(A._coerce(names, ("x", 3)), ["x", "3"])
        self.assertEqual(A.normalize_parameters("event_compare", {"events": "Lever, left"})["events"], ["Lever, left"])


class TestWindowAnalyses(unittest.TestCase):
    def setUp(self):
        self.c = make_cache()
        self.x, self.fs = self.c["x"], self.c["fs"]
        self.y = self.c["signals"]["normalized"]["y"]

    def test_zscore_window_is_the_smoothed_signal_z_scored_against_its_pre_event_baseline(self):
        r = A.run_analysis("zscore_window", self.c, {"center_s": 90.0, "pre_s": 10, "post_s": 20})
        sx, z = get_zscore_slice(self.x, smooth_signal(self.y, self.fs), 90.0, pre=10, post=20)
        w = r.tables["window"]
        self.assertEqual(list(w.columns), ["Channel", "time_from_center_s", "z_score"])
        assert_allclose(w["time_from_center_s"], sx - 90.0)
        assert_array_equal(w["z_score"].to_numpy(), z)
        self.assertEqual(set(w["Channel"]), {"Normalized (dF/F)"})
        peak = r.tables["peaks"].iloc[0]
        self.assertEqual(peak["Peak Z-score"], z[np.argmax(np.abs(z))])
        self.assertEqual(r.parameters, {"center_s": 90.0, "pre_s": 10.0, "post_s": 20.0, "signal": "normalized"})

    def test_a_different_signal_is_a_different_channel_with_its_own_label(self):
        r = A.run_analysis("zscore_window", self.c, {"center_s": 90.0, "signal": "main_driver"})
        self.assertEqual(set(r.tables["window"]["Channel"]), {"Main Driver (x465A)"})

    def test_a_window_outside_the_recording_is_an_error_not_an_empty_table(self):
        with self.assertRaisesRegex(A.AnalysisError, "Not enough data"):
            A.run_analysis("zscore_window", self.c, {"center_s": 5000.0})

    def test_auc_window_is_compute_auc_window(self):
        r = A.run_analysis("auc_window", self.c, {"center_s": 140.0, "pre_s": 5, "post_s": 10})
        want = compute_auc_window(self.x, self.y, 140.0, 5, 10)
        row = r.tables["auc"].iloc[0]
        self.assertEqual(list(r.tables["auc"].columns), ["Channel", "Total AUC", "Positive AUC", "Negative AUC", "Window Pre (s)", "Window Post (s)"])
        self.assertEqual((row["Total AUC"], row["Positive AUC"], row["Negative AUC"]), (want["total_auc"], want["positive_auc"], want["negative_auc"]))
        self.assertEqual((row["Window Pre (s)"], row["Window Post (s)"]), (5.0, 10.0))
        assert_array_equal(r.tables["window"]["value"].to_numpy(), want["seg_y"])

    def test_fft_window_is_compute_fft_slice_and_its_peaks(self):
        t = np.arange(20_000) / 100.0
        c = {**self.c, "x": t, "signals": {"normalized": {"label": "N", "y": np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.sin(2 * np.pi * 3 * t)}}}
        r = A.run_analysis("fft_window", c, {"center_s": 100.0, "pre_s": 30, "post_s": 30})
        f, p, _, _ = compute_fft_slice(t, c["signals"]["normalized"]["y"], 100.0, 100.0, pre=30, post=30)
        assert_array_equal(r.tables["spectrum"]["frequency_hz"].to_numpy(), f)
        assert_array_equal(r.tables["spectrum"]["power"].to_numpy(), p)
        peaks = r.tables["peaks"]
        self.assertEqual(list(peaks.columns), ["Channel", "Peak Rank", "Frequency (Hz)", "BPM", "Power"])
        self.assertAlmostEqual(peaks.iloc[0]["Frequency (Hz)"], 1.2, delta=0.05)
        self.assertAlmostEqual(peaks.iloc[0]["BPM"], peaks.iloc[0]["Frequency (Hz)"] * 60)
        self.assertEqual(list(peaks["Peak Rank"]), list(range(1, len(peaks) + 1)))
        self.assertEqual(peaks.iloc[0]["Frequency (Hz)"], find_fft_peaks(f, p)[0]["freq_hz"])

    def test_oxysoft_runs_every_channel(self):
        n = 6000
        x = np.arange(n) / 10.0
        c = {"source": "Oxysoft", "x": x, "fs": 10.0, "o2hb": np.vstack([np.sin(x), np.cos(x)]), "hhb": np.vstack([-np.sin(x), -np.cos(x)]),
             "thb": np.ones((2, n)), "markers": []}
        r = A.run_analysis("auc_window", c, {"center_s": 300.0, "pre_s": 5, "post_s": 5})
        self.assertEqual(list(r.tables["auc"]["Channel"]), ["Mean O2Hb", "Mean HHb", "Mean tHb"])
        no_thb = {k: v for k, v in c.items() if k != "thb"}
        self.assertEqual(list(A.run_analysis("auc_window", no_thb, {"center_s": 300.0}).tables["auc"]["Channel"]), ["Mean O2Hb", "Mean HHb"])

    def test_a_generic_table_uses_its_first_column(self):
        x = np.arange(500.0)
        c = {"source": "Generic", "x": x, "fs": 1.0, "y_columns": {"a": np.sin(x / 20), "b": x}, "markers": []}
        r = A.run_analysis("auc_window", c, {"center_s": 250.0, "pre_s": 20, "post_s": 20})
        self.assertEqual(list(r.tables["auc"]["Channel"]), ["Signal"])

    def test_a_recording_with_only_a_corrected_trace(self):
        c = {"source": "TDT", "x": self.x, "fs": self.fs, "corr": self.y, "markers": []}
        r = A.run_analysis("auc_window", c, {"center_s": 140.0})
        self.assertEqual(list(r.tables["auc"]["Channel"]), ["dF/F (corrected)"])


class TestCurveFit(unittest.TestCase):
    def setUp(self):
        x = np.arange(0, 100, 0.1)
        self.c = {"source": "TDT", "x": x, "fs": 10.0, "markers": [],
                  "signals": {"normalized": {"label": "N", "y": 3.0 * x + 2.0}}}

    def test_a_linear_fit_recovers_the_line_between_the_two_times(self):
        r = A.run_analysis("curve_fit", self.c, {"t1_s": 10.0, "t2_s": 30.0})
        fit = r.tables["fit"]
        self.assertEqual(list(fit.columns), ["Channel", "Model", "Parameter", "Value", "R2", "t1 (s)", "t2 (s)", "dt (s)"])
        self.assertEqual(list(fit["Parameter"]), ["m (slope)", "b (intercept)"])
        assert_allclose(fit["Value"], [3.0, 2.0], rtol=1e-9)
        self.assertAlmostEqual(fit.iloc[0]["R2"], 1.0)
        self.assertEqual((fit.iloc[0]["t1 (s)"], fit.iloc[0]["t2 (s)"], fit.iloc[0]["dt (s)"]), (10.0, 30.0, 20.0))
        self.assertEqual(r.summary["model"], "Linear  (y = mx + b)")

    def test_it_is_fit_model_to_segment_on_those_samples(self):
        model, p0, _ = pl.CURVE_FIT_MODELS["Linear  (y = mx + b)"]
        x, y = self.c["x"], self.c["signals"]["normalized"]["y"]
        i1, i2 = 100, 300
        want = fit_model_to_segment(x[i1:i2 + 1], y[i1:i2 + 1], model, p0)
        r = A.run_analysis("curve_fit", self.c, {"t1_s": x[i1], "t2_s": x[i2]})
        assert_array_equal(r.tables["fit"]["Value"].to_numpy(), want["popt"])
        assert_array_equal(r.tables["curve"]["fit"].to_numpy(), want["y_fit"])

    def test_the_two_times_snap_to_the_nearest_samples_in_either_order(self):
        a = A.run_analysis("curve_fit", self.c, {"t1_s": 10.02, "t2_s": 29.98})
        b = A.run_analysis("curve_fit", self.c, {"t1_s": 29.98, "t2_s": 10.02})
        self.assertEqual((a.tables["fit"].iloc[0]["t1 (s)"], a.tables["fit"].iloc[0]["t2 (s)"]), (10.0, 30.0))
        assert_array_equal(a.tables["fit"]["Value"].to_numpy(), b.tables["fit"]["Value"].to_numpy())

    def test_models_are_named_by_registry_name_or_short_id(self):
        names = {"linear": "Linear  (y = mx + b)", "exponential_decay": "Exponential Decay  (a*e^(-bx) + c)",
                 "double_exponential": "Double Exponential  (a*e^(-bx) + c*e^(-dx) + k)"}
        for short, full in names.items():
            self.assertEqual(A.resolve_curve_model(short), full)
            self.assertEqual(A.resolve_curve_model(full), full)
        self.assertEqual(A.resolve_curve_model("Exponential Decay"), names["exponential_decay"])
        self.assertEqual(A.resolve_curve_model("exponential-decay"), names["exponential_decay"])
        self.assertEqual(set(A.curve_model_ids()), {"linear", "exponential_decay", "exponential_rise", "gaussian", "sinusoidal", "double_exponential"})
        with self.assertRaisesRegex(A.ParameterError, "unknown curve-fit model"):
            A.resolve_curve_model("cubic")

    def test_an_exponential_decay_is_recovered(self):
        x = np.arange(0, 20, 0.1)
        c = {**self.c, "x": x, "signals": {"normalized": {"label": "N", "y": 4 * np.exp(-0.3 * x) + 1}}}
        r = A.run_analysis("curve_fit", c, {"t1_s": 0.0, "t2_s": 19.0, "model": "exponential_decay"})
        assert_allclose(r.tables["fit"]["Value"], [4.0, 0.3, 1.0], rtol=1e-4)

    def test_too_short_a_stretch_is_a_note_not_a_crash(self):
        r = A.run_analysis("curve_fit", self.c, {"t1_s": 10.0, "t2_s": 10.1})
        self.assertEqual(len(r.tables["fit"]), 0)
        self.assertTrue(any("fewer than 4 samples" in n for n in r.notes))


class TestEventPeth(unittest.TestCase):
    def setUp(self):
        self.c = make_cache()
        self.y = self.c["signals"]["normalized"]["y"]

    def test_differently_named_events_are_averaged_together_as_one(self):
        self.c["markers"] += [{"time": t, "label": "Cue", "color": "red", "fontsize": 8} for t in (65.0, 140.0)]   # 140 s: an instant L1P¹ has too
        r = A.run_analysis("event_peth", self.c, {"event": "press or cue", "events": ["L1P¹", "Cue"], "pre_s": 10, "post_s": 20})
        pooled = sorted(set(EVENTS) | {65.0})
        res, m, sel, mean, sem = self.expected(event_times=pooled)
        assert_array_equal(r.tables["zscore"]["z_score"].to_numpy(), mean)
        self.assertEqual((r.summary["n_events"], r.summary["n_trials"]), (6, 6))
        self.assertEqual(r.parameters["event"], "press or cue")
        self.assertEqual(r.parameters["event_times"], pooled)
        again = A.run_analysis("event_peth", {**self.c, "markers": [], "detected_markers": []}, r.parameters)     # a record needs no markers
        pd.testing.assert_frame_equal(again.tables["zscore"], r.tables["zscore"])
        with self.assertRaisesRegex(A.ParameterError, "no event named 'Nope'"):
            A.run_analysis("event_peth", self.c, {"event": "x", "events": ["L1P¹", "Nope"]})
        with self.assertRaisesRegex(A.ParameterError, "at least one event"):
            A.run_analysis("event_peth", self.c, {"event": "x", "events": []})

    def test_pooled_events_say_where_each_time_came_from(self):
        pooled = pl.pool_events({"a": [3.0, 1.0], "b": [2.0, 3.0], "c": [9.0]}, ["b", "a", "b"])
        self.assertEqual(pooled, {1.0: ["a"], 2.0: ["b"], 3.0: ["b", "a"]})
        self.assertEqual(list(pooled), [1.0, 2.0, 3.0])
        self.assertEqual(pl.pooled_event_name(["a", "b", "a"]), "a + b")
        self.assertEqual(pl.pooled_event_name(["a", "b", "c", "d", "e"]), "a + b + 3 more")

    def expected(self, event_times=EVENTS, pre=10.0, post=20.0, bin_s=1.0, selected=None):
        res = compute_event_zscore_peth(self.c["x"], smooth_signal(self.y, self.c["fs"]), event_times, pre, post)
        m = res["trial_matrix"]
        sel = list(range(m.shape[0])) if selected is None else selected
        mean, sem = compute_group_stats(m[sel])
        return res, m, sel, mean, sem

    def test_it_is_compute_event_zscore_peth_and_its_group_statistics(self):
        r = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20, "bin_s": 2})
        res, m, sel, mean, sem = self.expected(bin_s=2.0)
        assert_array_equal(r.tables["zscore"]["z_score"].to_numpy(), mean)
        assert_array_equal(r.tables["zscore"]["time_from_event_s"].to_numpy(), res["time_axis"])
        assert_array_equal(r.tables["mean_sem"]["sem"].to_numpy(), sem)
        self.assertEqual(r.summary["n_trials"], 5)
        self.assertEqual(r.summary["n_selected"], 5)
        auc = compute_auc_matrix(res["time_axis"], m)
        a = r.tables["auc"]
        self.assertEqual(list(a.columns), ["Trial", "Trial Event Time (s)", "Total AUC", "Positive AUC", "Negative AUC", "Checked"])
        self.assertEqual(list(a["Trial"][:5]), [1, 2, 3, 4, 5])                  # 1-based
        self.assertEqual(a.iloc[-1]["Trial"], "GROUP (checked only)")
        self.assertEqual(a.iloc[0]["Total AUC"], auc["per_trial"][0]["total_auc"])
        self.assertEqual(a.iloc[-1]["Total AUC"], compute_auc_from_trace(res["time_axis"], mean)["total_auc"])
        peri = compute_peri_event_matrix(res["time_axis"], m, 20.0, 2.0)
        pk = r.tables["peak"]
        self.assertEqual(list(pk.columns), ["Trial", "Trial Event Time (s)", "Peak Amplitude", "Time-to-Peak (s)", "Checked"])
        self.assertEqual(pk.iloc[0]["Peak Amplitude"], peri["per_trial"][0]["peak_amplitude"])
        self.assertEqual(pk.iloc[-1]["Peak Amplitude"], compute_peri_event_from_trace(res["time_axis"], mean, 20.0, 2.0)["peak_amplitude"])
        self.assertEqual(r.summary["group_peak"], pk.iloc[-1]["Peak Amplitude"])

    def test_the_time_resolved_tests_are_asked_for_and_leave_everything_else_as_it_was(self):
        plain = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
        asked = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20, "time_cluster": True, "time_bootstrap": True,
                                                       "time_alpha": 0.1})
        self.assertEqual([t for t in plain.tables if t.startswith("time_")], [])
        self.assertNotIn("time_methods", plain.summary)
        for name, table in plain.tables.items():
            pd.testing.assert_frame_equal(asked.tables[name], table)
        res, m, sel, mean, sem = self.expected()
        found = asked.tables["time_clusters"].query("significant")
        self.assertEqual(len(found), 1)
        self.assertEqual((found["sign"].iloc[0], found["p"].iloc[0]), (1, 2 / 32))                      # 5 trials: 2 of 32 sign flips
        self.assertGreaterEqual(found["start_s"].iloc[0], 0.0)                                          # the baseline (before the event) is not tested
        self.assertLess(found["start_s"].iloc[0], 0.2)
        band = asked.tables["time_band"]
        assert_array_equal(band["time_from_event_s"].to_numpy(), res["time_axis"])
        assert_allclose(band["mean"].to_numpy(), mean, rtol=1e-12)
        self.assertFalse(band.query("time_from_event_s < 0")["sustained"].any())
        self.assertTrue(band.query("0.5 < time_from_event_s < 2")["sustained"].all())
        self.assertEqual(asked.parameters["time_consecutive_s"], 0.5)                                    # the 0.5 s smoothing window
        self.assertEqual(list(asked.tables["time_tests"]["procedure"]), ["cluster permutation", "bootstrap"])
        self.assertEqual(asked.summary["time_significant_clusters"], 1)
        self.assertIn("trials as the units", asked.summary["time_methods"])
        self.assertIn("at least 0.5 s", asked.summary["time_methods"])
        again = A.run_analysis("event_peth", self.c, asked.parameters)
        for name, table in asked.tables.items():
            pd.testing.assert_frame_equal(again.tables[name], table)

    def test_too_few_trials_for_the_level_asked_for_is_said(self):
        r = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20, "time_cluster": True, "time_bootstrap": True})
        said = " ".join(r.notes)
        self.assertIn("with 5 trials the cluster test cannot go below p = 0.0625", said)
        self.assertIn("no bootstrap interval from fewer than 6 trials (there are 5)", said)
        self.assertNotIn("time_band", r.tables)
        self.assertFalse(r.tables["time_clusters"]["significant"].any())
        three = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20, "time_cluster": True, "selected_trials": [1, 2, 4]})
        self.assertEqual(int(three.tables["time_tests"]["n"].iloc[0]), 3)
        self.assertEqual(float(three.tables["time_tests"]["p_smallest"].iloc[0]), 0.25)

    def test_the_time_tested_follows_the_z_score_baseline(self):
        c = make_cache()
        c["pipeline"] = {"zscore.baseline_start_s": -8.0, "zscore.baseline_end_s": -3.0}
        r = A.run_analysis("event_peth", c, {"event": "L1P¹", "pre_s": 10, "post_s": 20, "time_bootstrap": True, "time_alpha": 0.1,
                                             "time_consecutive_s": 0.0})
        band = r.tables["time_band"]
        inside = band.query("-8 <= time_from_event_s < -3")
        self.assertFalse(inside["sustained"].any())
        outside = band.query("time_from_event_s < -8 or time_from_event_s >= -3")
        assert_array_equal(outside["sustained"].to_numpy(), outside["excludes_zero"].to_numpy())

    def test_settings_that_cannot_be_used_are_refused(self):
        for params, why in (({"time_cluster": True, "time_cluster_p": 2}, "cluster-forming"), ({"time_bootstrap": True, "time_alpha": 0}, "time_alpha"),
                            ({"time_cluster": True, "time_permutations": 5}, "permutations")):
            with self.assertRaisesRegex(A.ParameterError, why):
                A.run_analysis("event_peth", self.c, {"event": "L1P¹", **params})
        A.run_analysis("event_peth", self.c, {"event": "L1P¹", "time_cluster_p": 2})              # not asked for: not looked at

    def test_trial_numbers_are_one_based_with_each_trials_own_event_time(self):
        r = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
        t = r.tables["trials"]
        self.assertEqual(list(t.columns), ["Trial", "Trial Event Time (s)", "time_from_event_s", "z_score"])
        self.assertEqual(sorted(set(t["Trial"])), [1, 2, 3, 4, 5])
        self.assertEqual(sorted(set(t["Trial Event Time (s)"])), EVENTS)
        self.assertEqual(len(t), 5 * 300)

    def test_bin_columns_are_named_by_their_edges(self):
        r = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "post_s": 6, "pre_s": 5, "bin_s": 2})
        self.assertEqual(list(r.tables["bins"].columns), ["Trial", "Trial Event Time (s)", "Bin 0.0-2.0s Mean", "Bin 2.0-4.0s Mean",
                                                          "Bin 4.0-6.0s Mean", "Checked"])

    def test_fine_bins_are_named_with_enough_decimals_to_tell_them_apart(self):
        for bin_s, first, count in ((0.5, "Bin 0.0-0.5s Mean", 12), (0.05, "Bin 0.00-0.05s Mean", 120), (0.01, "Bin 0.00-0.01s Mean", 600)):
            r = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "post_s": 6, "pre_s": 5, "bin_s": bin_s})
            cols = list(r.tables["bins"].columns)
            self.assertEqual(len(cols), 3 + count, bin_s)                                      # Trial, Trial Event Time, Checked
            self.assertEqual(len(set(cols)), len(cols), bin_s)                                 # no two columns of one name
            self.assertEqual(cols[2], first)

    def test_a_result_with_fine_bins_travels_the_engine_with_its_tables(self):
        """A column name that repeats made the engine fail ('DataFrame' has no attribute 'tolist') when the tables were sent."""
        from PyATCLI.ops.common import tables_wire
        r = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "post_s": 6, "pre_s": 5, "bin_s": 0.01})
        wire = tables_wire(None, r.tables, "inline")
        self.assertEqual(len(wire["bins"]["data"]), len(r.tables["bins"].columns))
        self.assertEqual(len(wire["bins"]["data"]["Bin 0.00-0.01s Mean"]), len(r.tables["bins"]))

    def test_selecting_trials_changes_the_group_and_the_checked_column_but_not_the_per_trial_numbers(self):
        everything = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
        some = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20, "selected_trials": [2, 4]})
        _, m, sel, mean, sem = self.expected(selected=[1, 3])
        assert_array_equal(some.tables["zscore"]["z_score"].to_numpy(), mean)
        assert_array_equal(some.tables["mean_sem"]["sem"].to_numpy(), sem)
        self.assertEqual(sorted(set(some.tables["trials"]["Trial"])), [2, 4])                 # only the checked traces
        self.assertEqual(list(some.tables["auc"]["Checked"][:5]), [False, True, False, True, False])
        self.assertTrue(pd.isna(some.tables["auc"].iloc[-1]["Checked"]))
        assert_array_equal(some.tables["auc"].iloc[:5].drop(columns="Checked").to_numpy(),
                           everything.tables["auc"].iloc[:5].drop(columns="Checked").to_numpy())
        self.assertEqual((some.summary["n_trials"], some.summary["n_selected"]), (5, 2))

    def test_no_trials_selected_gives_a_zero_group(self):
        r = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20, "selected_trials": []})
        self.assertEqual(r.summary["n_selected"], 0)
        self.assertTrue((r.tables["zscore"]["z_score"] == 0).all())
        self.assertEqual(len(r.tables["trials"]), 0)

    def test_a_trial_that_does_not_exist_is_refused(self):
        with self.assertRaisesRegex(A.ParameterError, r"trial\(s\) \[9\] do not exist; there are 5"):
            A.run_analysis("event_peth", self.c, {"event": "L1P¹", "selected_trials": [1, 9]})

    def test_events_are_found_by_the_name_the_app_shows_including_renames(self):
        a = A.run_analysis("event_peth", self.c, {"event": "Lever¹", "pre_s": 10, "post_s": 20}, store_labels={"L1P": "Lever"})
        b = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
        assert_array_equal(a.tables["zscore"]["z_score"].to_numpy(), b.tables["zscore"]["z_score"].to_numpy())
        with self.assertRaisesRegex(A.ParameterError, "no event named 'L1P¹'"):
            A.run_analysis("event_peth", self.c, {"event": "L1P¹"}, store_labels={"L1P": "Lever"})

    def test_a_note_placed_by_hand_is_an_event_too(self):
        r = A.run_analysis("event_peth", self.c, {"event": "MyNote", "pre_s": 10, "post_s": 20})
        self.assertEqual(r.summary["n_trials"], 1)

    def test_an_unknown_event_lists_what_there_is(self):
        with self.assertRaisesRegex(A.ParameterError, "no event named 'Nope'.*L1P¹"):
            A.run_analysis("event_peth", self.c, {"event": "Nope"})

    def test_the_event_times_used_are_recorded_in_the_parameters_and_replay_exactly(self):
        r = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
        self.assertEqual(r.parameters["event_times"], EVENTS)
        again = A.run_analysis("event_peth", {**self.c, "markers": [], "detected_markers": []}, r.parameters)    # no markers needed
        for name in r.tables:
            pd.testing.assert_frame_equal(r.tables[name], again.tables[name])

    def test_an_event_with_no_samples_in_its_window_is_skipped_with_a_note(self):
        c = make_cache()
        c["detected_markers"].append(phase_marker(400.0, "high"))                  # the recording is 300 s long
        r = A.run_analysis("event_peth", c, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
        self.assertEqual((r.summary["n_events"], r.summary["n_trials"]), (6, 5))
        self.assertTrue(any("1 of 6" in n for n in r.notes))

    def test_an_event_with_no_usable_trial_is_an_error(self):
        with self.assertRaisesRegex(A.AnalysisError, "No usable trials"):
            A.run_analysis("event_peth", self.c, {"event": "x", "event_times": [5000.0], "pre_s": 10, "post_s": 20})

    def test_the_window_must_be_positive(self):
        with self.assertRaisesRegex(A.ParameterError, "must be positive"):
            A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 0})

    def test_it_always_analyses_the_normalized_signal(self):
        a = A.run_analysis("event_peth", self.c, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
        c = {**self.c, "signals": {"main_driver": self.c["signals"]["main_driver"], "normalized": self.c["signals"]["normalized"]}}
        b = A.run_analysis("event_peth", c, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
        assert_array_equal(a.tables["zscore"]["z_score"].to_numpy(), b.tables["zscore"]["z_score"].to_numpy())


def overview_cache(n=20_000, fs=100.0, seed=3, control=True):
    """A TDT recording with both streams: the 415 control, the 465 signal, what motion correction subtracted (raw = signal - fit) and the dF/F."""
    rng = np.random.default_rng(seed)
    x = np.arange(n) / fs
    iso = 5.0 + 0.1 * rng.standard_normal(n)
    driver = 10.0 + 0.5 * (iso - 5.0) + 0.3 * rng.standard_normal(n)
    fit = 0.5 * iso + 7.5
    raw = driver - fit
    dff = raw / 10.0
    cache = {"source": "TDT", "source_path": "C:/x/Rec", "store": "Rec", "x": x, "fs": fs, "raw": raw, "corr": dff,
             "detected_markers": [], "markers": [],
             "signals": {"normalized": {"label": "Normalized (dF/F)", "y": dff}, "main_driver": {"label": "Main Driver (x465A)", "y": driver}}}
    if control:
        cache["signals"]["isosbestic"] = {"label": "Isosbestic (x415A)", "y": iso}
    return cache, fit


class TestRecordingOverview(unittest.TestCase):
    """The whole recording's traces stacked, with the Z-score of the dF/F over the whole recording."""

    def setUp(self):
        self.c, self.fit = overview_cache()

    def run_it(self, **params):
        return A.run_analysis("recording_overview", self.c, params)

    def test_a_tdt_recording_gives_the_panels_of_an_overview(self):
        r = self.run_it()
        t = r.tables["overview"]
        self.assertEqual(list(t.columns), ["time_s", "Control", "Signal", "Control Fit", "Z-Score", "ΔF/F"])
        self.assertEqual(len(t), 20_000)
        assert_array_equal(t["time_s"].to_numpy(), self.c["x"])
        assert_array_equal(t["Control"].to_numpy(), self.c["signals"]["isosbestic"]["y"])
        assert_array_equal(t["Signal"].to_numpy(), self.c["signals"]["main_driver"]["y"])
        assert_array_equal(t["ΔF/F"].to_numpy(), self.c["signals"]["normalized"]["y"])
        assert_allclose(t["Control Fit"].to_numpy(), self.fit, rtol=0, atol=1e-12)          # the signal minus what was left after motion correction

    def test_the_standard_zscore_is_the_dff_less_its_mean_over_its_sd(self):
        r = self.run_it()
        dff = self.c["signals"]["normalized"]["y"]
        z = r.tables["overview"]["Z-Score"].to_numpy()
        assert_allclose(z, (dff - dff.mean()) / dff.std(), rtol=0, atol=1e-12)
        self.assertAlmostEqual(z.mean(), 0.0, places=9)
        self.assertAlmostEqual(z.std(), 1.0, places=9)
        self.assertEqual(r.summary["zscore_mean"], float(dff.mean()))
        self.assertEqual(r.summary["zscore_sd"], float(dff.std()))
        self.assertEqual(r.parameters, {"signal": "normalized", "method": "standard", "max_points": 0, "panels": None, "ratios": False})
        self.assertEqual(r.summary["panels"], ["Control", "Signal", "Control Fit", "Z-Score", "ΔF/F"])
        self.assertEqual(r.summary["available_panels"], r.summary["panels"])

    def test_the_robust_zscore_ignores_a_large_transient_when_scaling(self):
        dff = self.c["signals"]["normalized"]["y"].copy()
        dff[5000:5010] += 5.0                                                              # a big artefact
        self.c["signals"]["normalized"]["y"] = dff
        standard = self.run_it(method="standard").tables["overview"]["Z-Score"].to_numpy()
        robust = self.run_it(method="robust").tables["overview"]["Z-Score"].to_numpy()
        mu, sd = _baseline_mean_std(dff)
        assert_allclose(robust, (dff - mu) / sd, rtol=0, atol=1e-12)
        self.assertGreater(robust[5005], standard[5005])                                   # the artefact is not allowed to shrink its own z-score
        self.assertGreater(np.median(np.abs(robust)), np.median(np.abs(standard)))     # (the scale is the typical one, not the artefact's)

    def test_the_signal_to_score_can_be_chosen(self):
        driver = self.c["signals"]["main_driver"]["y"]
        z = self.run_it(signal="main_driver").tables["overview"]["Z-Score"].to_numpy()
        assert_allclose(z, (driver - driver.mean()) / driver.std(), rtol=0, atol=1e-12)
        with self.assertRaisesRegex(A.ParameterError, "signal: no signal 'nope'.*normalized"):
            self.run_it(signal="nope")
        with self.assertRaisesRegex(A.ParameterError, "method"):
            self.run_it(method="median")

    def test_without_a_control_stream_there_is_no_control_or_fit(self):
        self.c, _ = overview_cache(control=False)
        self.assertEqual(list(self.run_it().tables["overview"].columns), ["time_s", "Signal", "Z-Score", "ΔF/F"])

    def test_max_points_keeps_every_peak_and_dip_and_the_rows_stay_aligned(self):
        full = self.run_it().tables["overview"]
        small = self.run_it(max_points=1000).tables["overview"]
        self.assertLessEqual(len(small), 1000 + 10)
        self.assertGreater(len(small), 100)
        self.assertTrue(small["time_s"].is_monotonic_increasing)
        self.assertEqual((small["time_s"].iloc[0], small["time_s"].iloc[-1]), (full["time_s"].iloc[0], full["time_s"].iloc[-1]))
        for column in full.columns[1:]:
            self.assertEqual((small[column].min(), small[column].max()), (full[column].min(), full[column].max()), column)    # nothing lost
        merged = small.merge(full, on="time_s", suffixes=("", "_full"))                     # every kept row is a row of the whole, whole
        self.assertEqual(len(merged), len(small))
        for column in full.columns[1:]:
            assert_array_equal(merged[column].to_numpy(), merged[column + "_full"].to_numpy())
        self.assertEqual(self.run_it(max_points=1000).summary["n_samples"], 20_000)        # (the z-score is still taken over all of them)
        zs = small["Z-Score"].to_numpy()
        dff = self.c["signals"]["normalized"]["y"]
        self.assertAlmostEqual(zs.max(), (dff.max() - dff.mean()) / dff.std(), places=9)
        self.assertEqual(len(self.run_it(max_points=100_000).tables["overview"]), 20_000)  # more than there are: all of them

    def test_only_the_panels_asked_for_come_back_in_the_order_asked(self):
        full = self.run_it().tables["overview"]
        r = self.run_it(panels=["ΔF/F", "Signal"])
        t = r.tables["overview"]
        self.assertEqual(list(t.columns), ["time_s", "ΔF/F", "Signal"])
        for column in ("time_s", "ΔF/F", "Signal"):
            assert_array_equal(t[column].to_numpy(), full[column].to_numpy())
        self.assertEqual(r.parameters["panels"], ["ΔF/F", "Signal"])
        self.assertEqual(r.summary["panels"], ["ΔF/F", "Signal"])
        self.assertEqual(r.summary["available_panels"], ["Control", "Signal", "Control Fit", "Z-Score", "ΔF/F"])
        self.assertEqual(list(self.run_it(panels="Z-Score").tables["overview"].columns), ["time_s", "Z-Score"])        # one name: a list of one
        self.assertEqual(list(self.run_it(panels=["Signal", "Signal", "Control"]).tables["overview"].columns), ["time_s", "Signal", "Control"])

    def test_the_zscore_is_the_same_whichever_panels_are_kept_and_its_scale_is_still_reported(self):
        full = self.run_it()
        without = self.run_it(panels=["Control", "Signal"])
        self.assertNotIn("Z-Score", without.tables["overview"].columns)
        self.assertEqual((without.summary["zscore_mean"], without.summary["zscore_sd"]), (full.summary["zscore_mean"], full.summary["zscore_sd"]))
        only_z = self.run_it(panels=["Z-Score"], method="robust").tables["overview"]["Z-Score"].to_numpy()
        assert_array_equal(only_z, self.run_it(method="robust").tables["overview"]["Z-Score"].to_numpy())

    def test_a_panel_that_is_not_there_or_none_at_all_is_refused_naming_what_there_is(self):
        with self.assertRaisesRegex(A.ParameterError, "panels: no panel 'Nope'.*Control, Signal, Control Fit, Z-Score, ΔF/F"):
            self.run_it(panels=["Signal", "Nope"])
        with self.assertRaisesRegex(A.ParameterError, "panels: name at least one panel"):
            self.run_it(panels=[])
        self.c, _ = overview_cache(control=False)
        with self.assertRaisesRegex(A.ParameterError, "panels: no panel 'Control'.*Signal, Z-Score, ΔF/F"):
            self.run_it(panels=["Control"])

    def test_thinning_looks_after_the_panels_that_are_kept(self):
        full = self.run_it(panels=["Signal", "Z-Score"]).tables["overview"]
        small = self.run_it(panels=["Signal", "Z-Score"], max_points=400).tables["overview"]
        self.assertLessEqual(len(small), 400 + 4)
        for column in ("Signal", "Z-Score"):
            self.assertEqual((small[column].min(), small[column].max()), (full[column].min(), full[column].max()))

    def test_panels_can_be_chosen_for_any_recording(self):
        rng = np.random.default_rng(2)
        cache = {"source": "Generic", "x": np.arange(500) / 5.0, "fs": 5.0, "store": "t", "markers": [],
                 "y_columns": {"left": rng.standard_normal(500), "right": rng.standard_normal(500) + 3}}
        t = A.run_analysis("recording_overview", cache, {"panels": ["Z-Score (right)", "left"]}).tables["overview"]
        self.assertEqual(list(t.columns), ["time_s", "Z-Score (right)", "left"])

    def test_ratios_only_when_asked_for(self):
        plain = self.run_it()
        self.assertNotIn("ratio_medians", plain.summary)
        r = self.run_it(ratios=True)
        t = r.tables["overview"]
        self.assertEqual(list(t.columns), [*plain.tables["overview"].columns, "Signal / Control", "Signal / Control Fit"])
        pd.testing.assert_frame_equal(t[list(plain.tables["overview"].columns)], plain.tables["overview"])      # nothing else changes
        assert_allclose(t["Signal / Control"].to_numpy(), t["Signal"].to_numpy() / t["Control"].to_numpy(), rtol=1e-15)
        assert_allclose(t["Signal / Control Fit"].to_numpy(), t["Signal"].to_numpy() / t["Control Fit"].to_numpy(), rtol=1e-15)
        self.assertEqual(r.summary["ratio_medians"]["Signal / Control"], float(np.median(t["Signal / Control"])))
        self.assertEqual(r.notes, [])                                                          # the light was on all the way

    def test_a_ratio_is_left_empty_where_the_light_is_off(self):
        for signal in self.c["signals"].values():
            signal["y"] = signal["y"].copy()
        for key in ("isosbestic", "main_driver"):
            self.c["signals"][key]["y"][:1000] *= 0.001                                        # 10 s of dark at the start
        r = self.run_it(ratios=True)
        v = r.tables["overview"]["Signal / Control"].to_numpy()
        self.assertTrue(np.isnan(v[:1000]).all())
        self.assertTrue(np.isfinite(v[1000:]).all())
        self.assertEqual(len(r.notes), 1)
        self.assertIn("Signal / Control for 10.0 s", r.notes[0])
        self.assertAlmostEqual(r.summary["ratio_medians"]["Signal / Control"], float(np.median(v[1000:])), places=12)

    def test_thinned_ratios_keep_their_extremes_and_their_gaps(self):
        for key in ("isosbestic", "main_driver"):
            self.c["signals"][key]["y"] = self.c["signals"][key]["y"].copy()
        self.c["signals"]["main_driver"]["y"][[7_001, 15_003]] = [25.0, 4.0]                   # one high and one low sample of the ratio
        self.c["signals"]["isosbestic"]["y"][4_000:5_000] = 0.0                                # a gap
        full = self.run_it(ratios=True).tables["overview"]["Signal / Control"]
        t = self.run_it(ratios=True, max_points=2000).tables["overview"]
        self.assertLess(len(t), 6000)
        self.assertEqual((t["Signal / Control"].max(), t["Signal / Control"].min()), (full.max(), full.min()))
        self.assertTrue(t["Signal / Control"][(t["time_s"] >= 40) & (t["time_s"] < 50)].isna().all())

    def test_only_the_ratios_of_the_panels_that_are_kept(self):
        t = self.run_it(ratios=True, panels=["Signal", "Control"]).tables["overview"]
        self.assertEqual(list(t.columns), ["time_s", "Signal", "Control", "Signal / Control"])
        c, _ = overview_cache(control=False)
        t = A.run_analysis("recording_overview", c, {"ratios": True}).tables["overview"]
        self.assertEqual([col for col in t.columns if " / " in col], [])

    def test_a_flat_trace_has_a_zscore_of_zero_and_says_so(self):
        self.c["signals"]["normalized"]["y"] = np.full(20_000, 0.25)
        r = self.run_it()
        self.assertTrue((r.tables["overview"]["Z-Score"] == 0).all())
        self.assertIn("flat", r.notes[0])

    def test_an_oxysoft_recording_gives_each_channel_and_its_zscore(self):
        rng = np.random.default_rng(1)
        n = 3000
        cache = {"source": "Oxysoft", "x": np.arange(n) / 10.0, "fs": 10.0, "store": "Ox", "markers": [], "detected_markers": [],
                 "o2hb": rng.standard_normal((4, n)), "hhb": rng.standard_normal((4, n))}
        t = A.run_analysis("recording_overview", cache, {}).tables["overview"]
        self.assertEqual(list(t.columns), ["time_s", "Mean O2Hb", "Mean HHb", "Z-Score (Mean O2Hb)", "Z-Score (Mean HHb)"])
        y = t["Mean HHb"].to_numpy()
        assert_allclose(t["Z-Score (Mean HHb)"].to_numpy(), (y - y.mean()) / y.std(), rtol=0, atol=1e-12)

    def test_a_table_file_gives_every_column(self):
        rng = np.random.default_rng(2)
        cache = {"source": "Generic", "x": np.arange(500) / 5.0, "fs": 5.0, "store": "t", "markers": [],
                 "y_columns": {"left": rng.standard_normal(500), "right": rng.standard_normal(500) + 3}}
        t = A.run_analysis("recording_overview", cache, {}).tables["overview"]
        self.assertEqual(list(t.columns), ["time_s", "left", "right", "Z-Score (left)", "Z-Score (right)"])

    def test_the_same_answer_every_time(self):
        a, b = self.run_it(method="robust", max_points=2000), self.run_it(method="robust", max_points=2000)
        pd.testing.assert_frame_equal(a.tables["overview"], b.tables["overview"])


class TestEventCompare(unittest.TestCase):
    """Several events' average Z-scores side by side: each one is what event_peth gives for it, only put in one table."""

    SECOND = [60.0, 160.0]

    def setUp(self):
        self.c = make_cache()
        self.c["detected_markers"] += [phase_marker(t, "high", store="L2P") for t in self.SECOND]
        self.params = {"events": ["L1P¹", "L2P¹"], "pre_s": 10, "post_s": 20}

    def peth(self, event, **extra):
        return A.run_analysis("event_peth", self.c, {"event": event, "pre_s": 10, "post_s": 20, **extra})

    def test_each_event_is_what_event_peth_gives_for_it(self):
        r = A.run_analysis("event_compare", self.c, self.params)
        traces, summary = r.tables["traces"], r.tables["summary"]
        self.assertEqual(list(traces.columns), ["Event", "time_from_event_s", "mean", "sem", "n"])
        for event in ("L1P¹", "L2P¹"):
            one, rows = self.peth(event), traces[traces["Event"] == event]
            assert_array_equal(rows["time_from_event_s"].to_numpy(), one.tables["mean_sem"]["time_from_event_s"].to_numpy())
            assert_array_equal(rows["mean"].to_numpy(), one.tables["mean_sem"]["mean"].to_numpy())
            assert_array_equal(rows["sem"].to_numpy(), one.tables["mean_sem"]["sem"].to_numpy())
            self.assertEqual(set(rows["n"]), {one.summary["n_trials"]})
            row = summary[summary["Event"] == event].iloc[0]
            group_peak, group_auc, group_bins = (one.tables[t].iloc[-1] for t in ("peak", "auc", "bins"))
            self.assertEqual(row["Peak Amplitude"], group_peak["Peak Amplitude"])
            self.assertEqual(row["Time-to-Peak (s)"], group_peak["Time-to-Peak (s)"])
            self.assertEqual([row["Total AUC"], row["Positive AUC"], row["Negative AUC"]],
                             [group_auc["Total AUC"], group_auc["Positive AUC"], group_auc["Negative AUC"]])
            bin_cols = [c for c in one.tables["bins"].columns if c.startswith("Bin ")]
            self.assertEqual([row[c] for c in bin_cols], [group_bins[c] for c in bin_cols])

    def test_the_summary_has_a_row_per_event_with_its_counts_and_a_column_per_bin(self):
        r = A.run_analysis("event_compare", self.c, {**self.params, "bin_s": 5})
        s = r.tables["summary"]
        self.assertEqual(list(s.columns), ["Event", "Occurrences", "Trials", "Peak Amplitude", "Time-to-Peak (s)", "Total AUC", "Positive AUC",
                                           "Negative AUC", "Bin 0.0-5.0s Mean", "Bin 5.0-10.0s Mean", "Bin 10.0-15.0s Mean", "Bin 15.0-20.0s Mean"])
        self.assertEqual(list(s["Event"]), ["L1P¹", "L2P¹"])
        self.assertEqual(list(s["Occurrences"]), [5, 2])
        self.assertEqual(list(s["Trials"]), [5, 2])
        self.assertEqual(r.summary, {"n_events": 2, "n_trials": 7})
        self.assertEqual(r.notes, [])

    def test_fine_bins_have_a_column_each_with_a_name_of_its_own(self):
        from PyATCLI.ops.common import tables_wire
        for bin_s, first, last, count in ((0.05, "Bin 0.00-0.05s Mean", "Bin 19.95-20.00s Mean", 400), (0.01, "Bin 0.00-0.01s Mean", "Bin 19.99-20.00s Mean", 2000)):
            r = A.run_analysis("event_compare", self.c, {**self.params, "bin_s": bin_s})
            cols = [c for c in r.tables["summary"].columns if c.startswith("Bin ")]
            self.assertEqual((len(cols), cols[0], cols[-1]), (count, first, last), bin_s)
            self.assertEqual(len(set(r.tables["summary"].columns)), len(r.tables["summary"].columns), bin_s)
            wire = tables_wire(None, r.tables, "inline")                                       # the engine sends it to the window
            self.assertEqual(len(wire["summary"]["data"]), len(r.tables["summary"].columns))

    def test_events_are_in_the_order_asked_for_or_by_name_when_all_are_wanted(self):
        a = A.run_analysis("event_compare", self.c, {**self.params, "events": ["L2P¹", "L1P¹"]})
        self.assertEqual(list(a.tables["summary"]["Event"]), ["L2P¹", "L1P¹"])
        everything = A.run_analysis("event_compare", self.c, {"pre_s": 10, "post_s": 20})
        every_event = sorted(["L1P¹", "L1P⁰", "L2P¹", "MyNote"])                          # the fixture's low-phase markers are events too
        self.assertEqual(list(everything.tables["summary"]["Event"]), every_event)
        self.assertEqual(everything.parameters["events"], every_event)                      # what it looked up is recorded

    def test_a_name_listed_twice_is_one_event(self):
        r = A.run_analysis("event_compare", self.c, {**self.params, "events": ["L1P¹", "L1P¹", "L2P¹"]})
        self.assertEqual(list(r.tables["summary"]["Event"]), ["L1P¹", "L2P¹"])

    def test_one_event_is_its_own_mean_trace(self):
        r = A.run_analysis("event_compare", self.c, {**self.params, "events": ["L1P¹"]})
        assert_array_equal(r.tables["traces"]["mean"].to_numpy(), self.peth("L1P¹").tables["mean_sem"]["mean"].to_numpy())

    def test_events_are_found_by_the_name_the_app_shows_including_renames(self):
        a = A.run_analysis("event_compare", self.c, {**self.params, "events": ["Lever¹"]}, store_labels={"L1P": "Lever"})
        b = A.run_analysis("event_compare", self.c, {**self.params, "events": ["L1P¹"]})
        assert_array_equal(a.tables["traces"]["mean"].to_numpy(), b.tables["traces"]["mean"].to_numpy())
        self.assertEqual(set(a.tables["traces"]["Event"]), {"Lever¹"})

    def test_an_unknown_event_lists_what_there_is(self):
        with self.assertRaisesRegex(A.ParameterError, "no event named 'Nope'.*L1P¹"):
            A.run_analysis("event_compare", self.c, {**self.params, "events": ["L1P¹", "Nope"]})
        with self.assertRaisesRegex(A.ParameterError, "no events to compare"):
            A.run_analysis("event_compare", self.c, {**self.params, "events": []})

    def test_the_times_used_are_recorded_and_replay_exactly_without_the_markers(self):
        r = A.run_analysis("event_compare", self.c, self.params)
        self.assertEqual(r.parameters["event_groups"], {"L1P¹": EVENTS, "L2P¹": self.SECOND})
        again = A.run_analysis("event_compare", {**self.c, "markers": [], "detected_markers": []}, r.parameters)
        for name in r.tables:
            pd.testing.assert_frame_equal(r.tables[name], again.tables[name])

    def test_an_event_with_no_usable_trial_is_left_out_with_a_note_and_the_rest_are_compared(self):
        c = make_cache()
        c["detected_markers"].append(phase_marker(400.0, "high", store="L3P"))          # the recording is 300 s long
        r = A.run_analysis("event_compare", c, {"events": ["L1P¹", "L3P¹"], "pre_s": 10, "post_s": 20})
        self.assertEqual(list(r.tables["summary"]["Event"]), ["L1P¹"])
        self.assertEqual(set(r.tables["traces"]["Event"]), {"L1P¹"})
        self.assertEqual(len(r.notes), 1)
        self.assertIn("L3P¹: no usable trial", r.notes[0])

    def test_an_occurrence_too_close_to_the_edge_is_skipped_with_a_note(self):
        c = make_cache()
        c["detected_markers"].append(phase_marker(400.0, "high"))
        r = A.run_analysis("event_compare", c, {"events": ["L1P¹"], "pre_s": 10, "post_s": 20})
        row = r.tables["summary"].iloc[0]
        self.assertEqual((row["Occurrences"], row["Trials"]), (6, 5))
        self.assertTrue(any("1 of 6" in n for n in r.notes))

    def test_no_usable_trial_in_any_event_is_an_error(self):
        with self.assertRaisesRegex(A.AnalysisError, "No usable trials for any"):
            A.run_analysis("event_compare", self.c, {"event_groups": {"x": [5000.0], "y": [6000.0]}, "pre_s": 10, "post_s": 20})

    def test_the_window_must_be_positive(self):
        with self.assertRaisesRegex(A.ParameterError, "must be positive"):
            A.run_analysis("event_compare", self.c, {**self.params, "post_s": 0})

    def test_progress_follows_the_events(self):
        seen = []
        A.run_analysis("event_compare", self.c, self.params, progress=lambda fraction, message: seen.append(fraction))
        self.assertTrue(seen)
        self.assertEqual(seen, sorted(seen))
        self.assertLessEqual(seen[-1], 1.0)


class TestPeakFinder(unittest.TestCase):
    def setUp(self):
        self.c = make_cache()
        self.y = self.c["signals"]["normalized"]["y"]
        self.clean = smooth_signal(self.y, self.c["fs"])

    def test_whole_recording_finds_the_same_peaks_as_the_library(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "whole", "z_threshold": 2.0, "min_distance_s": 5.0})
        want = find_significant_peaks(self.c["x"], self.clean, z_threshold=2.0, min_distance_sec=5.0)
        self.assertEqual(list(r.tables["peaks"].columns), ["time_s", "z_score", "kind"])
        assert_array_equal(r.tables["peaks"]["time_s"].to_numpy(), [q["time"] for q in want])
        self.assertEqual(r.summary["n_peaks"], len(want))
        self.assertGreaterEqual(len(want), 1)

    def test_all_events_of_one_name(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "all_same_name", "event": "L1P¹", "z_threshold": 2.0, "pre_s": 5, "post_s": 10,
                                                    "n_shuffles": 0})
        want = find_peak_near_events(self.c["x"], self.clean, EVENTS, 5, 10, z_threshold=2.0)
        self.assertEqual(list(r.tables["alignment"].columns), ["Event Time (s)", "Found", "Latency (s)", "Z-score"])
        self.assertEqual(list(r.tables["alignment"]["Found"]), [w["found"] for w in want])
        self.assertEqual(r.summary["n_found"], sum(w["found"] for w in want))
        self.assertEqual(r.parameters["event_times"], EVENTS)

    def test_one_event(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "one_event", "event_time": 90.0, "z_threshold": 2.0, "pre_s": 5, "post_s": 10})
        self.assertEqual(len(r.tables["alignment"]), 1)
        self.assertEqual(r.tables["alignment"].iloc[0]["Event Time (s)"], 90.0)

    def test_not_found_rows_have_blank_latency_and_z(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "one_event", "event_time": 20.0, "z_threshold": 50.0, "pre_s": 5, "post_s": 10})
        row = r.tables["alignment"].iloc[0]
        self.assertFalse(row["Found"])
        self.assertTrue(pd.isna(row["Latency (s)"]) and pd.isna(row["Z-score"]))

    def test_scan_all_types_is_sorted_by_hit_rate(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "scan_all", "z_threshold": 3.0, "pre_s": 5, "post_s": 10, "n_shuffles": 0})
        scan = r.tables["scan"]
        self.assertEqual(list(scan.columns), ["Event", "Occurrences", "Found", "Hit Rate", "Avg Z (found only)"])
        self.assertEqual(set(scan["Event"]), {"L1P¹", "L1P⁰", "MyNote"})
        self.assertEqual(list(scan["Hit Rate"]), sorted(scan["Hit Rate"], reverse=True))
        self.assertEqual(set(r.tables["alignment"]["Event"]), set(scan["Event"]))

    def test_scan_all_records_the_groups_it_used_and_replays_without_the_markers(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "scan_all", "z_threshold": 3.0, "pre_s": 5, "post_s": 10})
        self.assertEqual(set(r.parameters["event_groups"]), {"L1P¹", "L1P⁰", "MyNote"})
        self.assertEqual(r.parameters["event_groups"]["L1P¹"], EVENTS)
        again = A.run_analysis("peak_finder", {**self.c, "markers": [], "detected_markers": []}, r.parameters)
        for name in r.tables:
            pd.testing.assert_frame_equal(r.tables[name], again.tables[name])

    def _with_an_early_transient(self):
        c = make_cache()
        y = c["signals"]["normalized"]["y"] + 1.5 * np.exp(-0.5 * ((c["x"] - 5.0) / 0.5) ** 2)
        return {**c, "signals": {"normalized": {"label": "Normalized (dF/F)", "y": y}}}

    def test_the_start_buffer_hides_the_peaks_at_the_start_of_the_recording(self):
        c = self._with_an_early_transient()
        whole = {"scope": "whole", "z_threshold": 2.0, "min_distance_s": 5.0}
        every = A.run_analysis("peak_finder", c, {**whole, "start_buffer_s": 0})
        default = A.run_analysis("peak_finder", c, whole)
        self.assertEqual(default.parameters["start_buffer_s"], 10.0)
        self.assertLess(every.tables["peaks"]["time_s"].min(), 10.0)
        self.assertGreaterEqual(default.tables["peaks"]["time_s"].min(), 10.0)
        self.assertEqual(len(every.tables["peaks"]) - len(default.tables["peaks"]), 1)

    def test_a_buffer_that_covers_the_recording_is_a_note_not_an_error(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "whole", "z_threshold": 2.0, "start_buffer_s": 1000})
        self.assertEqual(len(r.tables["peaks"]), 0)
        self.assertTrue(any("covers the whole recording" in n for n in r.notes))

    def test_events_come_with_their_chance_level_by_default(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "all_same_name", "event": "L1P¹", "z_threshold": 2.0, "pre_s": 5, "post_s": 10})
        self.assertEqual((r.parameters["n_shuffles"], r.parameters["seed"]), (1000, 0))
        alignment = r.tables["alignment"]
        self.assertEqual(list(alignment.columns), ["Event Time (s)", "Found", "Latency (s)", "Z-score", "p (shuffle)"])
        self.assertTrue(((alignment["p (shuffle)"] >= 1 / 1001) & (alignment["p (shuffle)"] <= 1)).all())
        self.assertTrue({"chance_hit_rate", "expected_found_by_chance", "p_shuffle"} <= set(r.summary))

    def test_the_chance_level_is_the_librarys(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "all_same_name", "event": "L1P¹", "z_threshold": 2.0, "pre_s": 5, "post_s": 10,
                                                    "n_shuffles": 200, "seed": 5})
        want = shuffle_null_near_events(self.c["x"], self.clean, EVENTS, 5, 10, z_threshold=2.0, n_shuffles=200, seed=5)
        assert_allclose(r.tables["alignment"]["p (shuffle)"].to_numpy(dtype=float), want["p_event"])
        self.assertEqual(r.summary["p_shuffle"], want["p_count"])

    def test_the_same_seed_gives_the_same_tables_and_no_shuffles_gives_no_chance_level(self):
        p = {"scope": "all_same_name", "event": "L1P¹", "z_threshold": 2.0, "pre_s": 5, "post_s": 10, "n_shuffles": 100}
        a, b = A.run_analysis("peak_finder", self.c, p), A.run_analysis("peak_finder", self.c, p)
        pd.testing.assert_frame_equal(a.tables["alignment"], b.tables["alignment"])
        off = A.run_analysis("peak_finder", self.c, {**p, "n_shuffles": 0})
        self.assertNotIn("p (shuffle)", off.tables["alignment"].columns)
        self.assertNotIn("p_shuffle", off.summary)

    def test_scan_all_adds_the_chance_rate_and_p_values_corrected_across_the_event_types(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "scan_all", "z_threshold": 3.0, "pre_s": 5, "post_s": 10, "n_shuffles": 100})
        scan = r.tables["scan"]
        self.assertEqual(list(scan.columns), ["Event", "Occurrences", "Found", "Hit Rate", "Avg Z (found only)",
                                              "Chance Hit Rate", "p (shuffle)", "p (Holm)"])
        tested = scan.dropna(subset=["p (shuffle)"])
        self.assertGreaterEqual(len(tested), 1)
        self.assertTrue((tested["p (Holm)"] >= tested["p (shuffle)"] - 1e-12).all())
        self.assertTrue((tested["p (Holm)"] <= 1.0).all())
        self.assertIn("p (shuffle)", r.tables["alignment"].columns)

    def test_a_recording_too_short_for_the_window_says_so_instead_of_failing(self):
        r = A.run_analysis("peak_finder", self.c, {"scope": "one_event", "event_time": 90.0, "z_threshold": 2.0, "pre_s": 200, "post_s": 200,
                                                    "n_shuffles": 50})
        self.assertTrue(any("no chance level" in n for n in r.notes))
        self.assertTrue(pd.isna(r.tables["alignment"]["p (shuffle)"]).all())

    def test_a_negative_buffer_or_shuffle_count_is_refused(self):
        for params in ({"scope": "whole", "start_buffer_s": -1}, {"scope": "all_same_name", "event": "L1P¹", "n_shuffles": -1}):
            with self.subTest(params=params), self.assertRaises(A.ParameterError):
                A.run_analysis("peak_finder", self.c, params)

    def test_event_groups_are_checked(self):
        p = A.normalize_parameters("peak_finder", {"scope": "scan_all", "event_groups": {"a": ["1", 2]}})
        self.assertEqual(p["event_groups"], {"a": [1.0, 2.0]})
        with self.assertRaises(A.ParameterError):
            A.normalize_parameters("peak_finder", {"scope": "scan_all", "event_groups": {"a": ["x"]}})

    def test_the_scope_needs_what_it_needs(self):
        with self.assertRaisesRegex(A.ParameterError, "one_event needs event_time"):
            A.run_analysis("peak_finder", self.c, {"scope": "one_event"})
        with self.assertRaisesRegex(A.ParameterError, "all_same_name needs event"):
            A.run_analysis("peak_finder", self.c, {"scope": "all_same_name"})


class TestEventIntervalsAndProcess(unittest.TestCase):
    def test_intervals_are_the_librarys_with_the_exports_column_names(self):
        c = make_cache()
        c["markers"] = c["detected_markers"][:6]
        r = A.run_analysis("event_intervals", c, {})
        t = r.tables["intervals"]
        self.assertEqual(list(t.columns), ["time_s", "store", "label", "phase", "dt_since_prev_same_store_s", "dt_since_prev_any_s"])
        self.assertEqual(len(t), 6)
        self.assertTrue(pd.isna(t.iloc[0]["dt_since_prev_any_s"]))
        self.assertEqual(r.summary["n_markers"], 6)

    def test_the_markers_measured_are_recorded_and_replay_without_the_recordings_markers(self):
        c = make_cache()
        c["markers"] = c["detected_markers"][:6]
        r = A.run_analysis("event_intervals", c, {})
        self.assertEqual(len(r.parameters["markers"]), 6)
        again = A.run_analysis("event_intervals", {**c, "markers": []}, r.parameters)
        pd.testing.assert_frame_equal(r.tables["intervals"], again.tables["intervals"])

    def test_nothing_to_measure_is_an_error(self):
        with self.assertRaisesRegex(A.AnalysisError, "No markers"):
            A.run_analysis("event_intervals", {**make_cache(), "markers": []}, {})

    def test_process_returns_every_signal_the_recording_offers(self):
        c = make_cache()
        t = A.run_analysis("process", c, {}).tables["trace"]
        self.assertEqual(list(t.columns), ["time_s", "normalized", "main_driver"])
        self.assertEqual(len(t), len(c["x"]))
        self.assertTrue(all(t[col].dtype == np.float64 for col in t.columns))

    def test_process_can_be_limited_and_refuses_an_unknown_signal(self):
        c = make_cache()
        self.assertEqual(list(A.run_analysis("process", c, {"signals": "main_driver"}).tables["trace"].columns), ["time_s", "main_driver"])
        with self.assertRaisesRegex(A.ParameterError, "no signal"):
            A.run_analysis("process", c, {"signals": "isosbestic"})

    def test_process_on_oxysoft_and_generic(self):
        n = 50
        ox = {"source": "Oxysoft", "x": np.arange(n) / 10.0, "fs": 10.0, "o2hb": np.ones((2, n)), "hhb": np.zeros((2, n)), "markers": []}
        self.assertEqual(list(A.run_analysis("process", ox, {}).tables["trace"].columns), ["time_s", "O2Hb 1", "O2Hb 2", "HHb 1", "HHb 2"])
        gen = {"source": "Generic", "x": np.arange(n, dtype=float), "fs": 1.0, "y_columns": {"a": np.ones(n), "b": np.zeros(n)}, "markers": []}
        self.assertEqual(list(A.run_analysis("process", gen, {}).tables["trace"].columns), ["time_s", "a", "b"])


class TestGroupFromSpec(unittest.TestCase):
    def spec(self):
        return A.GroupSpec(group_name="G", subjects=[{"subject": "S1", "folder": "f1"}, {"subject": "S2", "folder": "f2"}],
                           markers=["a"], metrics=["auc"])

    def test_a_spec_is_checked_before_anything_runs(self):
        bad = A.GroupSpec(group_name="G", subjects=[], markers=[])
        with mock.patch.object(A, "run_group_analysis") as run, self.assertRaisesRegex(A.ParameterError, "not usable"):
            A.run_group_from_spec(bad)
        run.assert_not_called()

    def test_a_dict_or_a_spec_are_both_accepted_and_the_tables_come_back(self):
        fake = mock.Mock()
        fake.frames.return_value = {"descriptives": pd.DataFrame({"a": [1]}), "empty": pd.DataFrame()}
        fake.notes = [{"text": "careful"}]
        fake.files = ["x.csv"]
        for spec in (self.spec(), self.spec().to_dict()):
            with mock.patch.object(A, "run_group_analysis", return_value=fake) as run:
                result, raw = A.run_group_from_spec(spec, out_dir="out")
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs["out_dir"], "out")
            self.assertEqual(list(result.tables), ["descriptives"])                  # empty tables are left out
            self.assertEqual((result.kind, result.notes, result.summary["files"]), (A.GROUP_KIND, ["careful"], ["x.csv"]))
            self.assertIs(raw, fake)
            self.assertEqual(result.parameters, self.spec().to_dict())


class TestDeterminism(unittest.TestCase):
    def test_running_twice_gives_identical_tables(self):
        c = make_cache()
        for kind, params in (("event_peth", {"event": "L1P¹", "pre_s": 10, "post_s": 20}), ("zscore_window", {"center_s": 90.0}),
                             ("event_compare", {"events": ["L1P¹", "MyNote"], "pre_s": 10, "post_s": 20}),
                             ("fft_window", {"center_s": 100.0}), ("auc_window", {"center_s": 100.0}),
                             ("curve_fit", {"t1_s": 10.0, "t2_s": 20.0})):
            a, b = A.run_analysis(kind, c, params), A.run_analysis(kind, c, params)
            for name in a.tables:
                with self.subTest(kind, table=name):
                    pd.testing.assert_frame_equal(a.tables[name], b.tables[name])

    def test_float32_input_gives_the_same_tables(self):
        c = make_cache()
        c32 = {**c, "x": c["x"].astype(np.float32), "signals": {k: {**v, "y": v["y"].astype(np.float32)} for k, v in c["signals"].items()}}
        c64 = {**c32, "x": c32["x"].astype(np.float64), "signals": {k: {**v, "y": v["y"].astype(np.float64)} for k, v in c32["signals"].items()}}
        a, b = A.run_analysis("zscore_window", c32, {"center_s": 90.0}), A.run_analysis("zscore_window", c64, {"center_s": 90.0})
        pd.testing.assert_frame_equal(a.tables["window"], b.tables["window"])
        self.assertTrue(all(t[col].dtype != np.float32 for t in a.tables.values() for col in t.columns))


if __name__ == "__main__":
    unittest.main()
