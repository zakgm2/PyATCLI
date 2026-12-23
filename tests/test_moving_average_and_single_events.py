"""A moving average of the whole recording as the dF/F baseline (dff.f0_method running_mean), and comparing single occurrences instead of averages
(event_compare's single_times)."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

import PyATCLI as pl
from PyATCLI import pipeline, provenance
from PyATCLI.analyses import ParameterError
from PyATCLI.sources import processing_TDT as P

from tests.test_group_run import TempDirCase, make_tdt_folder


def brute_mean(y, fs, window_s):
    half = max(1, int(round(window_s * fs / 2)))
    return np.array([np.nanmean(y[max(0, i - half):i + half + 1]) for i in range(len(y))])


class TestTheMovingAverageBaseline(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.fs = 100.0
        self.y = 80 + np.linspace(0, -10, 1500) + rng.normal(0, 0.5, 1500)

    def test_it_is_the_average_of_the_window_centred_on_each_sample(self):
        for window in (0.5, 3.0, 20.0):
            with self.subTest(window):
                assert_allclose(P.running_mean_baseline(self.y, self.fs, window), brute_mean(self.y, self.fs, window), rtol=1e-12)

    def test_a_window_longer_than_the_recording_is_its_mean(self):
        assert_allclose(P.running_mean_baseline(self.y, self.fs, 1000.0), np.full(len(self.y), self.y.mean()), rtol=1e-12)

    def test_a_large_level_does_not_cost_precision(self):
        y = 1e7 + self.y
        assert_allclose(P.running_mean_baseline(y, self.fs, 2.0) - 1e7, brute_mean(self.y, self.fs, 2.0), rtol=1e-8)

    def test_samples_that_are_not_finite_are_left_out(self):
        y = self.y.copy()
        y[100:110] = np.nan
        out = P.running_mean_baseline(y, self.fs, 2.0)
        self.assertTrue(np.isfinite(out).all())
        assert_allclose(out, brute_mean(y, self.fs, 2.0), rtol=1e-12)

    def test_an_empty_recording_is_empty(self):
        self.assertEqual(len(P.running_mean_baseline(np.array([]), self.fs, 2.0)), 0)

    def test_it_is_a_choice_of_f0_with_the_running_window(self):
        options = pipeline.PipelineOptions({"dff.f0_method": "running_mean", "dff.f0_window_s": 3.0})
        assert_allclose(P.f0_trend(self.y, self.fs, options), P.running_mean_baseline(self.y, self.fs, 3.0))
        self.assertEqual(P.f0_trend(self.y, self.fs, options).dtype, np.float64)

    def test_the_methods_paragraph_and_the_record_say_so(self):
        text = pl.methods_text({"dff.f0_method": "running_mean"}, software=False)
        self.assertIn("then divided by a moving average of the 465 nm channel (60 s window)", text)
        record = provenance.pipeline_parameters("ols", {"dff.f0_method": "running_mean", "dff.f0_window_s": 30.0})
        self.assertEqual(record["photobleaching"]["model"], "moving average of the 465 stream")
        self.assertIn("window of 30 s centred on every sample", record["photobleaching"]["fit"])


class RecordingCase(TempDirCase):
    def setUp(self):
        super().setUp()
        self.patch_block(duration=20.0)                                             # L1P pressed at 3 s and 12 s
        self.folder = make_tdt_folder(self.tmp, "Rat7-250101-101010")
        self.cache = pl.load_recording(self.folder)["cache"]

    def peth(self, **parameters):
        return pl.run_analysis("event_peth", self.cache, {"event": "L1P¹", "pre_s": 2.0, "post_s": 4.0, **parameters})


class TestSingleOccurrences(RecordingCase):
    def compare(self, **parameters):
        return pl.run_analysis("event_compare", self.cache, {"pre_s": 2.0, "post_s": 4.0, **parameters})

    def test_each_occurrence_is_a_series_of_its_own_and_is_the_trial_event_peth_shows(self):
        times = [m["time"] for m in self.cache["detected_markers"] if m["store"] == "L1P" and m["phase"] == "high"]
        result = self.compare(single_times={"L1P¹": times})
        names = list(result.tables["summary"]["Event"])
        self.assertEqual(names, ["L1P¹ @ 3.00 s", "L1P¹ @ 12.00 s"])
        self.assertEqual(list(result.tables["summary"]["Trials"]), [1, 1])
        trials = self.peth().tables["trials"]
        for number, name in enumerate(names, start=1):
            traces = result.tables["traces"]
            mine = traces[traces["Event"] == name]
            assert_allclose(mine["mean"].to_numpy(), trials[trials["Trial"] == number]["z_score"].to_numpy())
            self.assertTrue((mine["sem"] == 0).all() and (mine["n"] == 1).all())

    def test_occurrences_of_different_events_can_be_put_together(self):
        result = self.compare(single_times={"L1P¹": [3.0], "L1P⁰": [13.0]})
        self.assertEqual(list(result.tables["summary"]["Event"]), ["L1P¹ @ 3.00 s", "L1P⁰ @ 13.00 s"])
        self.assertEqual(result.parameters["single_times"], {"L1P¹": [3.0], "L1P⁰": [13.0]})

    def test_events_named_beside_them_are_not_used(self):
        result = self.compare(events=["L1P⁰"], single_times={"L1P¹": [3.0]})
        self.assertEqual(list(result.tables["summary"]["Event"]), ["L1P¹ @ 3.00 s"])

    def test_one_with_nothing_of_the_recording_in_its_window_is_left_out_and_said(self):
        result = self.compare(single_times={"L1P¹": [3.0, 40.0]})                  # the recording is 20 s long
        self.assertEqual(len(result.tables["summary"]), 1)
        self.assertTrue(any("40.00 s" in n and "left out" in n for n in result.notes), result.notes)

    def test_times_that_would_read_alike_get_a_third_decimal(self):
        result = self.compare(single_times={"L1P¹": [3.0, 3.001]})
        self.assertEqual(list(result.tables["summary"]["Event"]), ["L1P¹ @ 3.000 s", "L1P¹ @ 3.001 s"])

    def test_nothing_to_compare_is_a_parameter_error(self):
        with self.assertRaisesRegex(ParameterError, "no occurrences"):
            self.compare(single_times={})


if __name__ == "__main__":
    unittest.main()
