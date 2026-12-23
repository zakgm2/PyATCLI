"""The z-score against one baseline region of a recording (zscore.reference recording_region): every trial of a recording shares the level and spread of a
stretch of its dF/F that was picked by hand. It is chosen in times of the recording as recorded (splices move it), saved with the recording, and a group
analysis takes each recording's own."""

import json
import os
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal

import PyATCLI as pl
from PyATCLI import pipeline, provenance, saved_state
from PyATCLI import reproduce as R
from PyATCLI.analysis.group import GroupSpec, run as group_run
from PyATCLI.analysis.group.report import REPORT_FILENAME
from PyATCLI.analysis.peak_finder import find_peak_near_events, shuffle_null_near_events
from PyATCLI.analysis.shared import window_around
from PyATCLI.analysis.zscore_peth import baseline_level_and_spread
from PyATCLI.engine import wire
from PyATCLI.ops import OpError

from tests.test_engine import SessionCase
from tests.test_group_run import TempDirCase, make_tdt_folder, simulated_loader, simulated_spec
from tests.test_reproduce import export

REGION = {"zscore.reference": "recording_region", "zscore.region_start_s": 5.0, "zscore.region_end_s": 9.0}


def synthetic(n=6000, fs=100.0, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return t, np.cumsum(rng.normal(0, 0.05, n)) + rng.normal(0, 0.2, n)


def by_hand(t, y, start, end, statistic="mean_sd"):
    return baseline_level_and_spread(y[(t >= start) & (t < end)], statistic)


class TestTheRegionAsAnOption(unittest.TestCase):
    def test_each_event_is_the_default_and_the_two_times_are_chosen_for_each_recording(self):
        self.assertEqual(pipeline.PipelineOptions()["zscore.reference"], "each_event")
        options = {o["name"]: o for step in pipeline.describe()["steps"] for o in step["options"]}
        self.assertEqual([name for name, o in options.items() if o["per_recording"]], ["zscore.region_start_s", "zscore.region_end_s"])

    def test_it_has_to_run_forwards(self):
        with self.assertRaisesRegex(ValueError, "zscore.region_start_s"):
            pipeline.PipelineOptions({"zscore.region_start_s": 9.0, "zscore.region_end_s": 5.0})

    def test_it_can_be_put_on_an_open_recording(self):
        self.assertEqual(pipeline.live_override(None, REGION)["zscore.region_end_s"], 9.0)

    def test_the_record_says_which_samples(self):
        self.assertEqual(provenance.pipeline_parameters("ols", REGION)["zscore"]["baseline"],
                         "the samples from 5 to 9 s of the recording as recorded, the same for all its events")
        self.assertIn("chosen for it", provenance.pipeline_parameters("ols", {"zscore.reference": "recording_region"})["zscore"]["baseline"])

    def test_no_stretch_of_the_window_is_then_the_baseline(self):
        self.assertIsNone(pl.zscore_baseline_window(REGION, 3, 6))


class TestTheArithmetic(unittest.TestCase):
    def setUp(self):
        self.t, self.y = synthetic()

    def test_the_level_and_spread_are_the_regions(self):
        for statistic in ("mean_sd", "median_mad"):
            with self.subTest(statistic):
                options = {**REGION, "zscore.statistic": statistic}
                assert_allclose(pl.region_reference(self.t, self.y, options), by_hand(self.t, self.y, 5.0, 9.0, statistic), rtol=1e-14)

    def test_each_event_has_no_one_reference(self):
        self.assertIsNone(pl.region_reference(self.t, self.y, None))

    def test_every_event_is_z_scored_with_the_same_two_numbers(self):
        level, spread = by_hand(self.t, self.y, 5.0, 9.0)
        result = pl.compute_event_zscore_peth(self.t, self.y, [15.0, 30.0, 45.0], 2.0, 3.0, options=REGION)
        for event, row in zip(result["trial_event_times"], result["trial_matrix"]):
            x, segment = window_around(self.t, self.y, event, pre=2.0, post=3.0)
            assert_allclose(row, np.interp(result["time_axis"], x - event, (segment - level) / spread), rtol=1e-9, atol=1e-12)

    def test_a_single_window_too(self):
        level, spread = by_hand(self.t, self.y, 5.0, 9.0)
        x, z = pl.get_zscore_slice(self.t, self.y, 30.0, pre=1.0, post=1.0, options=REGION)
        assert_allclose(z, (window_around(self.t, self.y, 30.0, pre=1.0, post=1.0)[1] - level) / spread, rtol=1e-12)

    def test_peaks_near_events_and_their_chance_are_judged_against_it(self):
        found = find_peak_near_events(self.t, self.y, [15.0, 40.0], 2.0, 3.0, z_threshold=0.0, options=REGION)
        level, spread = by_hand(self.t, self.y, 5.0, 9.0)
        for r in found:
            z = (window_around(self.t, self.y, r["event_time"], pre=2.0, post=3.0)[1] - level) / spread
            self.assertAlmostEqual(r["z_score"], z[np.argmax(z)], places=10)
        null = shuffle_null_near_events(self.t, self.y, [15.0, 40.0], 2.0, 3.0, z_threshold=1.0, n_shuffles=50, options=REGION)
        self.assertTrue(null["available"])

    def test_what_cannot_be_used_is_said_in_words(self):
        for change, words in (({"zscore.region_end_s": None}, "no baseline region has been chosen"),
                              ({"zscore.region_start_s": 100.0, "zscore.region_end_s": 120.0}, r"holds 0 samples of the recording \(it runs from 0 to 59.99 s\)"),
                              ({"zscore.region_start_s": 5.0, "zscore.region_end_s": 5.5}, "holds 50 samples")):
            with self.subTest(words):
                with self.assertRaisesRegex(pl.NoBaselineRegion, words):
                    pl.compute_event_zscore_peth(self.t, self.y, [30.0], 2.0, 3.0, options={**REGION, **change})
        with self.assertRaisesRegex(pl.NoBaselineRegion, "is flat"):
            pl.region_reference(self.t, np.ones_like(self.y), REGION)

    def test_the_time_resolved_tests_then_look_at_every_time(self):
        result = pl.compute_event_zscore_peth(self.t, self.y, [15.0, 20.0, 30.0, 40.0, 45.0, 50.0], 2.0, 3.0, options=REGION)
        done = pl.event_time_tests(result["time_axis"], result["trial_matrix"], 2.0, {"cluster": True}, options=REGION)
        self.assertIn("at every time of the window", done["summary"]["time_methods"])


class TestSplicesMoveIt(unittest.TestCase):
    CUTS = [{"mode": "cut_out", "start": 1.0, "end": 3.0}, {"mode": "keep_inside", "start": 0.0, "end": 50.0},
            {"mode": "cut_out", "start": 20.0, "end": 24.0}]

    def test_a_time_goes_to_the_spliced_axis_and_back(self):
        self.assertEqual(pl.spliced_time(10.0, self.CUTS), 8.0)
        self.assertEqual(pl.spliced_time(30.0, self.CUTS), 24.0)
        for t in (0.5, 4.0, 15.0, 30.0, 45.0):
            self.assertAlmostEqual(pl.recorded_time(pl.spliced_time(t, self.CUTS), self.CUTS), t)
        self.assertEqual(pl.spliced_time(2.0, self.CUTS), 1.0)                       # (inside what was cut: where the cut is)

    def test_the_options_an_analysis_reads_follow(self):
        cache = {"pipeline": pipeline.PipelineOptions(REGION).to_dict(), "applied_splices": [{"mode": "cut_out", "start": 1.0, "end": 3.0}]}
        options = pl.zscore_options(cache)
        self.assertEqual((options["zscore.region_start_s"], options["zscore.region_end_s"]), (3.0, 7.0))
        self.assertEqual(cache["pipeline"]["zscore.region_start_s"], 5.0)            # what the recording keeps stays in its own time

    def test_one_that_was_cut_out_altogether_is_said(self):
        cache = {"pipeline": pipeline.PipelineOptions(REGION).to_dict(), "applied_splices": [{"mode": "cut_out", "start": 4.0, "end": 10.0}]}
        with self.assertRaisesRegex(pl.NoBaselineRegion, "cut out by a splice"):
            pl.zscore_options(cache)


class RecordingCase(TempDirCase):
    def setUp(self):
        super().setUp()
        self.patch_block(duration=20.0)                                             # L1P pressed at 3 s and 12 s
        self.folder = make_tdt_folder(self.tmp, "Rat7-250101-101010")

    def trials(self, cache):
        return pl.run_analysis("event_peth", cache, {"event": "L1P¹", "pre_s": 2.0, "post_s": 4.0}).tables["trials"]["z_score"].to_numpy()

    def smoothed(self, cache):
        return pl.smooth_signal(pl.normalized_signal(cache)[2], cache["fs"], window_sec=cache["pipeline"]["smoothing.window_s"])


class TestARecording(RecordingCase):
    def test_event_peth_uses_the_region_saved_with_it(self):
        saved_state.set_pipeline(self.folder, {"zscore.region_start_s": 5.0, "zscore.region_end_s": 9.0})
        cache = pl.load_recording(self.folder, pipeline={"zscore.reference": "recording_region"})["cache"]
        expected = pl.compute_event_zscore_peth(cache["x"], self.smoothed(cache), [3.0, 12.0], 2.0, 4.0, options=REGION)
        assert_allclose(self.trials(cache), expected["trial_matrix"].ravel(), rtol=1e-12, atol=1e-12)

    def test_with_none_chosen_the_analysis_says_to_choose_one(self):
        cache = pl.load_recording(self.folder, pipeline={"zscore.reference": "recording_region"})["cache"]
        with self.assertRaisesRegex(pl.NoBaselineRegion, "no baseline region has been chosen"):
            self.trials(cache)

    def test_a_splice_before_it_leaves_the_same_stretch_of_signal(self):
        options = {**REGION, "zscore.region_start_s": 10.0, "zscore.region_end_s": 15.0}
        cache = pl.load_recording(self.folder, pipeline=options)["cache"]
        spliced, applied = pl.apply_splices(cache, [{"mode": "cut_out", "start": 6.0, "end": 8.0}])
        self.assertEqual(spliced["applied_splices"], applied)
        moved = pl.zscore_options(spliced)
        self.assertAlmostEqual(moved["zscore.region_start_s"], 8.0)
        self.assertAlmostEqual(moved["zscore.region_end_s"], 13.0)

    def test_a_record_made_with_it_replays_to_the_same_numbers_after_another_region_is_chosen(self):
        path, result, _ = export(self.folder, os.path.join(self.tmp, "out"), "event_peth", {"event": "L1P¹", "pre_s": 2.0, "post_s": 4.0}, pipeline=REGION)
        saved_state.set_pipeline(self.folder, {"zscore.region_start_s": 1.0, "zscore.region_end_s": 2.5})
        pd.testing.assert_frame_equal(R.reproduce(path).result.tables["trials"], result.tables["trials"])

    def test_the_methods_paragraph_of_the_recording_says_the_region(self):
        saved_state.set_pipeline(self.folder, REGION)
        self.assertIn("one baseline region of its dF/F, from 5 to 9 s of the recording", pl.methods_text(self.folder, software=False))


class TestThroughTheEngine(SessionCase):
    def setUp(self):
        super().setUp()
        self.folder = make_tdt_folder(self.tmp, "Rat7-250101-101010")
        self.wired = self.open(self.folder)

    def test_a_reference_that_names_a_region_is_z_scored_against_it(self):
        ref = {"id": self.wired["id"], "markers": [], "pipeline": REGION}
        answer = self.call("compute.event_peth", {"recording": ref, "event_times": [4.0, 14.0], "pre": 2.0, "post": 3.0})
        matrix = wire.decode(answer["result"]["data"], answer["result"]["directory"], mmap=False)["trial_matrix"]
        cache = pl.load_recording(self.folder, pipeline=REGION)["cache"]
        y = pl.smooth_signal(pl.normalized_signal(cache)[2], cache["fs"], window_sec=cache["pipeline"]["smoothing.window_s"])
        assert_array_equal(matrix, pl.compute_event_zscore_peth(cache["x"], y, [4.0, 14.0], 2.0, 3.0, options=cache["pipeline"])["trial_matrix"])

    def test_without_a_region_it_is_the_requests_fault_not_a_crash(self):
        ref = {"id": self.wired["id"], "markers": [], "pipeline": {"zscore.reference": "recording_region"}}
        with self.assertRaises(pl.NoBaselineRegion) as caught:
            self.call("compute.event_peth", {"recording": ref, "event_times": [4.0], "pre": 2.0, "post": 3.0})
        from PyATCLI.ops import error_info
        self.assertEqual(error_info(caught.exception)["code"], "invalid_input")

    def test_the_trace_to_pick_a_region_on_comes_without_opening_the_recording(self):
        saved_state.set_pipeline(self.folder, {"zscore.region_start_s": 5.0, "zscore.region_end_s": 9.0})
        saved_state.write_saved_splices(self.folder, [{"mode": "cut_out", "start": 1.0, "end": 2.0}])
        before = self.call("recording.list", {})["open"]
        answer = self.call("compute.trace", {"recording": self.folder, "load": {"regression_method": "ols"}})
        self.assertEqual(self.call("recording.list", {})["open"], before)                       # (nothing is opened to be kept)
        arrays = wire.decode(answer["result"]["data"], answer["result"]["directory"], mmap=False)
        cache = pl.load_recording(self.folder, regression_method="ols")["cache"]
        assert_array_equal(arrays["x"], cache["x"])
        assert_array_equal(arrays["y"], pl.normalized_signal(cache)[2])
        self.assertEqual(answer["splices"], [{"mode": "cut_out", "start": 1.0, "end": 2.0}])
        self.assertEqual((answer["pipeline"]["zscore.region_start_s"], answer["pipeline"]["zscore.region_end_s"]), (5.0, 9.0))

    def test_a_scan_says_which_recordings_have_a_region_saved(self):
        other = make_tdt_folder(self.tmp, "Rat8-250101-101010")
        saved_state.set_pipeline(self.folder, {"zscore.region_start_s": 5.0, "zscore.region_end_s": 9.0})
        scans = self.call("group.scan", {"folders": [self.folder, other]})["scans"]
        self.assertEqual([s["region"] for s in scans], [[5.0, 9.0], None])


class TestAGroup(TempDirCase):
    def loader(self, regions_seen):
        load, _ = simulated_loader(n_sub=3)

        def with_pipeline(folder, regression_method, store_labels, progress, pipeline=None):
            regions_seen.append(None if pipeline is None else (pipeline.get("zscore.region_start_s"), pipeline.get("zscore.region_end_s")))
            return load(folder, regression_method, store_labels, progress)

        return with_pipeline, load

    def spec(self, **kw):
        spec = simulated_spec(n_sub=3, signal="zscore", pipeline={"zscore.reference": "recording_region"}, **kw)
        for i, entry in enumerate(spec.subjects):
            entry["region"] = [1.0 + i, 20.0 + i]
        return spec

    def test_every_trial_of_a_recording_is_corrected_by_its_own_region(self):
        seen = []
        load, plain = self.loader(seen)
        results = group_run.run_group_analysis(self.spec(), load=load)
        self.assertEqual(seen, [(1.0, 20.0), (2.0, 21.0), (3.0, 22.0)])
        for i in range(3):
            data = plain(f"f{i}", "ols", None, None)
            y = pl.smooth_signal(data["y"], 100.0, window_sec=0.5)
            level, spread = by_hand(data["x"], y, 1.0 + i, 20.0 + i)
            mine = results.trials[results.trials["subject"] == f"S{i}"]
            assert_allclose(mine["baseline_mean"].to_numpy(), level, rtol=1e-12)
            assert_allclose(mine["baseline_sd"].to_numpy(), spread, rtol=1e-12)
            event = float(mine.iloc[0]["event_time"])
            response = y[(data["x"] >= event) & (data["x"] <= event + 10.0)]
            z = (response - level) / spread
            self.assertAlmostEqual(mine.iloc[0]["peak"], z[np.argmax(np.abs(z))], places=9)

    def test_the_baseline_window_of_the_settings_does_not_matter_then(self):
        self.assertEqual(self.spec(baseline=(5.0, 1.0)).problems(), [])
        self.assertTrue(simulated_spec(n_sub=3, baseline=(5.0, 1.0)).problems())

    def test_a_region_that_is_not_two_times_forwards_is_said(self):
        spec = self.spec()
        spec.subjects[1]["region"] = [5.0, 5.0]
        self.assertTrue(any("baseline region is two times" in p for p in spec.problems()))

    def test_recordings_without_one_are_all_named_before_anything_is_loaded(self):
        seen = []
        load, _ = self.loader(seen)
        spec = self.spec()
        del spec.subjects[0]["region"], spec.subjects[2]["region"]
        with self.assertRaisesRegex(pl.NoBaselineRegion, "none has been chosen for: S0, S2"):
            group_run.run_group_analysis(spec, load=load)
        self.assertEqual(seen, [])

    def test_the_one_saved_with_a_recording_is_used_and_written_down(self):
        folders = [make_tdt_folder(self.tmp, f"Rat{i}-250101-101010") for i in range(2)]
        saved_state.set_pipeline(folders[0], {"zscore.region_start_s": 3.0, "zscore.region_end_s": 8.0})
        saved_state.set_pipeline(folders[1], {"zscore.region_start_s": 4.0, "zscore.region_end_s": 9.0})
        spec = GroupSpec(group_name="G", subjects=[{"subject": "a", "folder": folders[0]}, {"subject": "b", "folder": folders[1], "region": [1.0, 2.5]}],
                         markers=["L1P¹"], pipeline={"zscore.reference": "recording_region"})
        self.assertEqual(group_run.recording_regions(spec), [(3.0, 8.0), (1.0, 2.5)])
        path = group_run.write_group_settings(os.path.join(self.tmp, "G"), spec, [{"folder": f, "block_name": "b", "start_time": "", "groups": {}, "n_splices": 0,
                                                                                  "n_saved_markers": 0} for f in folders])
        with open(path, encoding="utf-8") as f:
            written = json.load(f)["spec"]["subjects"]
        self.assertEqual([s["region"] for s in written], [[3.0, 8.0], [1.0, 2.5]])

    def test_a_region_in_the_settings_options_is_the_same_times_for_all(self):
        spec = simulated_spec(n_sub=2, pipeline=REGION)
        self.assertEqual(group_run.recording_regions(spec), [(5.0, 9.0), (5.0, 9.0)])

    def test_the_report_lists_the_regions_and_says_what_was_done(self):
        load, _ = self.loader([])
        out = os.path.join(self.tmp, "out")
        group_run.run_group_analysis(self.spec(time_tests={"cluster": True}), out_dir=out, load=load)
        with open(os.path.join(out, REPORT_FILENAME), encoding="utf-8") as f:
            report = f.read()
        self.assertIn("baseline one region of each recording", report)
        self.assertIn("  S1: 2 to 21 s", report)
        self.assertIn("z-score against the recording's baseline region", report)
        self.assertIn("chosen by hand in each recording (listed in the report)", " ".join(report.split()))
        self.assertIn("at every time point of the window", " ".join(report.split()))
        self.assertNotIn("baseline -10 to -6 s", report)


class TestARealRecordingInAGroup(TempDirCase):
    def test_the_region_follows_the_splices_saved_with_it(self):
        self.patch_block(duration=20.0)
        folder = make_tdt_folder(self.tmp, "Rat7-250101-101010")
        saved_state.add_splice(folder, "cut_out", 6.0, 8.0)
        data = group_run.load_group_recording(folder, pipeline={**REGION, "zscore.region_start_s": 10.0, "zscore.region_end_s": 15.0})
        assert_allclose(data["region"], (8.0, 13.0))
        self.assertFalse(any("region" in w for w in data["warnings"]), data["warnings"])

    def test_without_a_region_asked_for_there_is_none(self):
        self.patch_block(duration=20.0)
        folder = make_tdt_folder(self.tmp, "Rat7-250101-101010")
        self.assertIsNone(group_run.load_group_recording(folder)["region"])


if __name__ == "__main__":
    unittest.main()
