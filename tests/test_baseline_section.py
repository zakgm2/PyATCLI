"""A dF/F baseline taken from one section of the recording (dff.f0_method section_mean), the options that can be put on a recording that is open (the z-score
baseline and the smoothing, through the reference a request names it by: what the app's Baseline button does), and the stretch before each event it chooses."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import PyATCLI as pl
from PyATCLI import pipeline, provenance
from PyATCLI.engine import wire
from PyATCLI.ops import OpError
from PyATCLI.sources import processing_TDT as P

from tests.test_engine import SessionCase
from tests.test_group_run import TempDirCase, make_tdt_folder

FS = 100.0
SECTION = {"dff.f0_method": "section_mean", "dff.f0_start_s": 10.0, "dff.f0_end_s": 20.0}
EARLIER = {"zscore.baseline_start_s": -1.5, "zscore.baseline_end_s": -0.5}


class TestAFlatF0FromOneSection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.t = np.arange(6000) / FS
        self.f415 = 50 + rng.normal(0, 0.3, self.t.size)
        self.f465 = 100 - 0.05 * self.t + 0.8 * (self.f415 - 50) + rng.normal(0, 0.3, self.t.size)
        self.level = self.f465[(self.t >= 10) & (self.t <= 20)].mean()

    def test_it_is_the_mean_of_the_section_for_every_sample(self):
        f0 = P.section_mean_baseline(self.f465, FS, 10.0, 20.0, x=self.t)
        assert_allclose(f0, np.full(self.t.size, self.level), rtol=1e-14)
        self.assertEqual(f0.dtype, np.float64)

    def test_an_end_that_is_not_set_is_the_recordings(self):
        for start, end, inside in ((None, 20.0, self.t <= 20), (50.0, None, self.t >= 50), (None, None, self.t >= 0)):
            with self.subTest((start, end)):
                assert_allclose(P.section_mean_baseline(self.f465, FS, start, end, x=self.t)[0], self.f465[inside].mean(), rtol=1e-14)

    def test_the_times_are_those_of_the_time_axis(self):
        f0 = P.section_mean_baseline(self.f465, FS, 110.0, 120.0, x=self.t + 100.0)
        assert_allclose(f0[0], self.level, rtol=1e-14)
        assert_allclose(P.section_mean_baseline(self.f465, FS, 10.0, 20.0)[0], self.level, rtol=1e-14)      # no axis: from the first sample

    def test_samples_that_are_not_finite_are_left_out(self):
        y = self.f465.copy()
        y[1200:1300] = np.nan
        assert_allclose(P.section_mean_baseline(y, FS, 10.0, 20.0, x=self.t)[0], np.nanmean(y[(self.t >= 10) & (self.t <= 20)]), rtol=1e-14)

    def test_a_section_the_recording_does_not_have_is_said_with_where_the_recording_runs(self):
        with self.assertRaisesRegex(ValueError, r"from 100 s to 200 s holds 0 samples of the recording \(it runs from 0 to 59.99 s\)"):
            P.section_mean_baseline(self.f465, FS, 100.0, 200.0, x=self.t)

    def test_with_a_reference_the_motion_corrected_465_is_divided_by_it(self):
        out = P.compute_dff(self.f465, self.f415, FS, options={**SECTION, "denoise.enabled": False}, x=self.t)
        assert_allclose(out["f0"], np.full(self.t.size, self.level), rtol=1e-14)
        assert_allclose(out["dff"], out["raw"] / self.level, rtol=1e-12)

    def test_without_a_reference_it_is_f_minus_f0_over_f0(self):
        out = P.compute_dff(self.f465, None, FS, options={**SECTION, "denoise.enabled": False}, x=self.t)
        assert_allclose(out["dff"], (self.f465 - self.level) / self.level, rtol=1e-12)

    def test_the_section_changes_nothing_for_another_method(self):
        plain = P.compute_dff(self.f465, self.f415, FS, x=self.t)
        with_section = P.compute_dff(self.f465, self.f415, FS, options={"dff.f0_start_s": 10.0, "dff.f0_end_s": 20.0}, x=self.t)
        assert_array_equal(plain["dff"], with_section["dff"])

    def test_the_start_has_to_be_before_the_end(self):
        with self.assertRaisesRegex(ValueError, "dff.f0_start_s"):
            pipeline.PipelineOptions({"dff.f0_start_s": 20.0, "dff.f0_end_s": 10.0})

    def test_the_methods_paragraph_and_the_record_say_which_section(self):
        self.assertIn("then divided by the mean of the 465 nm channel from 10 s to 20 s (one constant F0)", pl.methods_text(SECTION, software=False))
        self.assertIn("the mean of the 465 nm channel from the start to 20 s",
                      pl.methods_text({"dff.f0_method": "section_mean", "dff.f0_end_s": 20.0}, software=False))
        self.assertIn("the mean of the 465 nm channel over the whole recording", pl.methods_text({"dff.f0_method": "section_mean"}, software=False))
        record = provenance.pipeline_parameters("ols", SECTION)
        self.assertEqual(record["photobleaching"]["model"], "mean of one section of the 465 stream (a constant)")
        self.assertIn("from 10 s to 20 s", record["photobleaching"]["fit"])


class TestARecordingOpenedWithASection(TempDirCase):
    def test_its_dff_is_made_with_it(self):
        self.patch_block(duration=30.0)
        folder = make_tdt_folder(self.tmp, "Rat7-250101-101010")
        cache = pl.load_recording(folder, pipeline=SECTION)["cache"]
        signals = cache["signals"]
        reference = signals["isosbestic"]["y"] if "isosbestic" in signals else None
        want = P.compute_dff(signals["main_driver"]["y"], reference, cache["fs"], options=SECTION, x=cache["x"])
        assert_array_equal(cache["corr"], want["corr"])
        self.assertFalse(np.array_equal(cache["corr"], pl.load_recording(folder)["cache"]["corr"]))


class TestWhatCanBePutOnAnOpenRecording(unittest.TestCase):
    def test_the_smoothing_and_the_z_score_baseline_can(self):
        values = pipeline.live_override(None, {"smoothing.window_s": 1, "zscore.baseline_start_s": -2})
        self.assertEqual((values["smoothing.window_s"], values["zscore.baseline_start_s"]), (1.0, -2.0))
        self.assertEqual(set(values), set(pipeline.defaults()))

    def test_what_was_chosen_before_stays_where_nothing_new_is_said(self):
        values = pipeline.live_override({"denoise.cutoff_hz": 8.0, "zscore.statistic": "median_mad"}, {"zscore.baseline_end_s": -0.5})
        self.assertEqual((values["denoise.cutoff_hz"], values["zscore.statistic"], values["zscore.baseline_end_s"]), (8.0, "median_mad", -0.5))

    def test_what_the_recording_was_processed_with_cannot(self):
        for name, value in (("dff.f0_method", "linear"), ("denoise.cutoff_hz", 8.0), ("motion.fit_end_s", 100.0)):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, f"{name}: .*open it again"):
                    pipeline.live_override(None, {name: value})

    def test_a_name_or_a_value_that_is_not_one_is_said(self):
        with self.assertRaisesRegex(ValueError, "unknown pipeline option"):
            pipeline.live_override(None, {"zscore.nonesuch": 1})
        with self.assertRaisesRegex(ValueError, "zscore.statistic must be one of"):
            pipeline.live_override(None, {"zscore.statistic": "mode"})


class TestOptionsInAReference(SessionCase):
    TIMES = [4.0, 9.0, 14.0, 19.0]

    def setUp(self):
        super().setUp()
        self.folder = make_tdt_folder(self.tmp, "Rat7-250101-101010")
        self.wired = self.open(self.folder)
        self.ref = {"id": self.wired["id"], "markers": []}

    def matrix(self, ref):
        answer = self.call("compute.event_peth", {"recording": ref, "event_times": self.TIMES, "pre": 2.0, "post": 3.0})
        return wire.decode(answer["result"]["data"], answer["result"]["directory"], mmap=False)["trial_matrix"]

    def library(self, options):
        cache = pl.load_recording(self.folder, pipeline=options)["cache"]
        y = pl.normalized_signal(cache)[2]
        clean = pl.smooth_signal(y, cache["fs"], window_sec=cache["pipeline"]["smoothing.window_s"])
        return pl.compute_event_zscore_peth(cache["x"], clean, self.TIMES, 2.0, 3.0, options=cache["pipeline"])["trial_matrix"]

    def test_the_z_score_baseline_given_is_the_one_used_and_the_recording_stays_as_it_was(self):
        changed = self.matrix({**self.ref, "pipeline": EARLIER})
        assert_array_equal(changed, self.library(EARLIER))
        plain = self.matrix(self.ref)
        assert_array_equal(plain, self.library(None))
        self.assertFalse(np.array_equal(changed, plain))

    def test_the_smoothing_too(self):
        assert_array_equal(self.matrix({**self.ref, "pipeline": {"smoothing.window_s": 1.0}}), self.library({"smoothing.window_s": 1.0}))

    def test_an_analysis_and_a_splice_see_it(self):
        ref = {**self.ref, "splices": [{"mode": "cut_out", "start": 11.0, "end": 12.0}], "pipeline": EARLIER}
        answer = self.call("run", {"kind": "event_peth", "recording": ref, "tables": "inline",
                                   "parameters": {"event": "x", "event_times": self.TIMES, "pre_s": 2.0, "post_s": 3.0}})
        plain = self.call("run", {"kind": "event_peth", "recording": {**ref, "pipeline": {}}, "tables": "inline",
                                  "parameters": {"event": "x", "event_times": self.TIMES, "pre_s": 2.0, "post_s": 3.0}})
        self.assertNotEqual(answer["tables"]["trials"], plain["tables"]["trials"])

    def test_the_methods_paragraph_is_of_it(self):
        text = self.call("methods.text", {"recording": {**self.ref, "pipeline": EARLIER}})["text"]
        self.assertIn("1.5 s before the event until 0.5 s before the event", text)

    def test_an_option_of_the_processing_is_refused(self):
        with self.assertRaises(OpError) as caught:
            self.matrix({**self.ref, "pipeline": {"dff.f0_method": "linear"}})
        self.assertEqual(caught.exception.code, "invalid_input")
        self.assertIn("open it again", str(caught.exception))


class TestTheStretchBeforeEachEvent(unittest.TestCase):
    def test_it_is_cut_to_the_window_around_the_event(self):
        self.assertEqual(pl.zscore_baseline_window(None, 3, 6), (-3.0, 0.0))
        self.assertEqual(pl.zscore_baseline_window({"zscore.baseline_start_s": -10, "zscore.baseline_end_s": -0.5}, 3, 6), (-3.0, -0.5))
        self.assertEqual(pl.zscore_baseline_window({"zscore.baseline_end_s": 9}, 3, 6), (-3.0, 6.0))

    def test_one_outside_the_window_is_the_whole_window_as_the_z_score_takes_it(self):
        self.assertEqual(pl.zscore_baseline_window({"zscore.baseline_start_s": -10, "zscore.baseline_end_s": -8}, 3, 6), (-3.0, 6.0))

    def test_one_that_was_chosen_has_to_run_forwards_inside_the_window(self):
        for fine in ((-2.0, -0.5), (None, -1.0), (None, 0.0), (-5.0, 4.0)):
            pl.check_event_baseline(*fine, 5.0, 4.0)
        for wrong, words in (((1.0, 0.0), "from an earlier to a later time"), ((-9.0, -1.0), "reaches outside the window"),
                             ((-1.0, 6.0), "reaches outside the window"), ((None, float("nan")), "from an earlier to a later time")):
            with self.subTest(wrong):
                with self.assertRaisesRegex(ValueError, words):
                    pl.check_event_baseline(*wrong, 5.0, 4.0)


if __name__ == "__main__":
    unittest.main()
