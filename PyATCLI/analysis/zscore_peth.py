"""
analysis/zscore_peth.py
------------------------
Single-click Z-Score PETH: extract and z-score a window around one
event. get_zscore_slice is also the shared building block event_peth.py
and peak_finder.py call per-event/per-trial, so a bug fix or behavior
change here (e.g. how the baseline is protected from artefacts) applies
everywhere a peri-event window gets z-scored, not just this one tool.
"""

import numpy as np

from .. import pipeline
from ..numeric import as_float64
from ..splice import spliced_time
from .shared import window_around

# How far (in robust SDs) a baseline sample may sit from the baseline's median before it is pulled in for the
# mean/SD — see _baseline_mean_std. Named so provenance can report it.
BASELINE_ROBUST_SD = 5.0
ZSCORE_STATISTICS = ("mean_sd", "median_mad")
ZSCORE_REFERENCES = ("each_event", "recording_region")
REGION_SAMPLES = 100        # the fewest samples a baseline region of a recording may hold


class NoBaselineRegion(ValueError):
    """Trials are to be z-scored against a region of the recording (zscore.reference recording_region), and none has been chosen for it, or the one
    chosen cannot be used."""


def _check_baseline_window(values):
    start, end = values["zscore.baseline_start_s"], values["zscore.baseline_end_s"]
    if start is not None and not start < end:
        raise ValueError(f"zscore.baseline_start_s ({start:g}) must be before zscore.baseline_end_s ({end:g})")
    start, end = values["zscore.region_start_s"], values["zscore.region_end_s"]
    if start is not None and end is not None and not start < end:
        raise ValueError(f"zscore.region_start_s ({start:g}) must be before zscore.region_end_s ({end:g})")


pipeline.register_step("zscore", "Z-score baseline", 50, [
    pipeline.Option("zscore", "reference", "choice", "each_event", "Z-score against", "each_event: every trial against its own baseline, the stretch "
                    "before the event given below. recording_region: every trial of a recording against one region of its dF/F that you trust, so all its "
                    "events share one mean and SD; the region is chosen on each recording and saved with it.", choices=ZSCORE_REFERENCES),
    pipeline.Option("zscore", "baseline_start_s", "seconds_or_none", None, "Baseline from", "Where the baseline a trial is z-scored against starts, in seconds from "
                    "the event (negative is before it). None: the start of the window.", unit="s"),
    pipeline.Option("zscore", "baseline_end_s", "float", 0.0, "Baseline until", "Where the baseline ends, in seconds from the event. 0: at the event (the samples "
                    "before it are the baseline).", unit="s"),
    pipeline.Option("zscore", "region_start_s", "seconds_or_none", None, "Region from", "recording_region: where this recording's baseline region starts, "
                    "in seconds of the recording as recorded (before any splice).", unit="s", per_recording=True),
    pipeline.Option("zscore", "region_end_s", "seconds_or_none", None, "Region until", "recording_region: where this recording's baseline region ends.",
                    unit="s", per_recording=True),
    pipeline.Option("zscore", "statistic", "choice", "mean_sd", "Z-score by", "mean_sd: (x - mean) / SD of the baseline, with the few samples far from its median "
                    "pulled in first; median_mad: (x - median) / (1.4826 x MAD), which large deviations in the baseline hardly move.", choices=ZSCORE_STATISTICS),
], check=_check_baseline_window, live=True)


def _how(options, what):
    """"using ...": the level and the spread a trial is z-scored with, taken from `what` ("that baseline", "that region")."""
    if options["zscore.statistic"] == "median_mad":
        return f"the median and the median absolute deviation (scaled by 1.4826) of {what}"
    return (f"the mean and standard deviation of {what}, after samples more than {BASELINE_ROBUST_SD:g} robust standard deviations "
            "(1.4826 x the median absolute deviation) from its median were pulled in to that limit")


@pipeline.sentence("zscore")
def _zscore_sentence(options, state):
    if uses_region(options):
        first, last = options["zscore.region_start_s"], options["zscore.region_end_s"]
        where = "chosen by hand in each recording" if first is None or last is None else f"from {first:g} to {last:g} s of the recording"
        return (f"Every trial of a recording was z-scored against one baseline region of its dF/F, {where}, the same for all its events, "
                f"using {_how(options, 'that region')}")
    start, end = options["zscore.baseline_start_s"], options["zscore.baseline_end_s"]
    if start is None and end == 0:
        baseline = "the samples before the event"
    else:
        first = "the start of the window" if start is None else f"{abs(start):g} s {'before' if start < 0 else 'after'} the event"
        last = "the event" if end == 0 else f"{abs(end):g} s {'before' if end < 0 else 'after'} the event"
        baseline = f"the samples from {first} until {last}"
    return f"Each trial was z-scored against its own baseline, {baseline}, using {_how(options, 'that baseline')}"


def uses_region(options):
    """Whether the options z-score every trial against one baseline region of its recording (zscore.reference recording_region)."""
    return pipeline.PipelineOptions.from_dict(options)["zscore.reference"] == "recording_region"


def region_reference(time_array, signal, options=None):
    """(level, spread) that every trial of a recording is z-scored against under zscore.reference recording_region, taken from the samples of `signal`
    (the trace the trials are cut from, on `time_array`) from zscore.region_start_s up to zscore.region_end_s, times on that axis. None for each_event,
    where every trial has a baseline of its own. NoBaselineRegion, in words, if no region has been chosen, if it holds fewer than REGION_SAMPLES samples
    of the recording, or if it is flat."""
    options = pipeline.PipelineOptions.from_dict(options)
    if not uses_region(options):
        return None
    start, end = options["zscore.region_start_s"], options["zscore.region_end_s"]
    if start is None or end is None:
        raise NoBaselineRegion("no baseline region has been chosen for this recording yet: pick the stretch of its dF/F to z-score against "
                               "(zscore.region_start_s and zscore.region_end_s)")
    time_array, signal = as_float64(time_array), as_float64(signal)
    samples = signal[np.searchsorted(time_array, start, side="left"):np.searchsorted(time_array, end, side="left")]
    samples = samples[np.isfinite(samples)]
    if samples.size < REGION_SAMPLES:
        runs = f" (it runs from {time_array[0]:g} to {time_array[-1]:g} s)" if time_array.size else ""
        raise NoBaselineRegion(f"the baseline region from {start:g} to {end:g} s holds {samples.size} samples of the recording{runs}; "
                               f"it needs at least {REGION_SAMPLES}")
    level, spread = baseline_level_and_spread(samples, options["zscore.statistic"])
    if _flat(samples, spread):
        raise NoBaselineRegion(f"the baseline region from {start:g} to {end:g} s is flat: there is no spread to z-score by")
    return float(level), float(spread)


def _flat(baseline, spread):
    """Whether a baseline's spread is down at floating-point rounding level next to its own size (a relative test, so it does not depend on the units)."""
    return spread == 0 or spread <= 1e-12 * (np.max(np.abs(baseline)) if baseline.size else 0.0)


def zscore_options(cache):
    """The options an analysis of the recording `cache` z-scores with: those it carries, with its baseline region (kept in times of the recording as
    recorded) moved onto the time axis its splices leave. NoBaselineRegion if the splices cut the whole region out."""
    options = pipeline.options_of(cache)
    splices = (cache or {}).get("applied_splices")
    if not splices or not uses_region(options):
        return options
    start, end = options["zscore.region_start_s"], options["zscore.region_end_s"]
    if start is None or end is None:
        return options
    first, last = spliced_time(start, splices), spliced_time(end, splices)
    if not first < last:
        raise NoBaselineRegion(f"the baseline region of this recording ({start:g} to {end:g} s) has been cut out by a splice: choose another")
    return options.with_values({"zscore.region_start_s": first, "zscore.region_end_s": last})


def zscore_baseline_window(options, pre, post):
    """(start, end) in seconds from the event: the stretch of a window of `pre` s before and `post` s after it that the options' z-score baseline takes — the part
    before the event by default. Where the options' baseline lies outside the window altogether, the whole window, which is what get_zscore_slice falls back to.
    None under zscore.reference recording_region, where no stretch of the window is the baseline."""
    values = pipeline.PipelineOptions.from_dict(options)
    if uses_region(values):
        return None
    start, end = values["zscore.baseline_start_s"], values["zscore.baseline_end_s"]
    first = -float(pre) if start is None else max(float(start), -float(pre))
    last = min(float(end), float(post))
    return (first, last) if first < last else (-float(pre), float(post))


def check_event_baseline(start, end, pre, post):
    """ValueError, in words, if the stretch from `start` to `end` seconds from the event (start None: from where the window starts) cannot be the baseline
    of a window of `pre` s before the event and `post` s after it: it has to run forwards and lie inside the window."""
    first = -float(pre) if start is None else float(start)
    last = float(end)
    if not (np.isfinite(first) and np.isfinite(last) and first < last):
        raise ValueError(f"the baseline must run from an earlier to a later time, not {first:g} to {last:g} s")
    if first < -float(pre) - 1e-9 or last > float(post) + 1e-9:
        raise ValueError(f"the baseline {first:g} to {last:g} s reaches outside the window around the event ({-float(pre):g} to {float(post):g} s)")


def get_zscore_slice(time_array, signal, center_t, window=None, pre=None, post=None, options=None, reference=None):
    """
    Extract and z-score a time window around an event.

    Supports either a symmetric `window` (split evenly before/after
    center_t, legacy behaviour) or an asymmetric `pre`/`post` pair — e.g.
    10s before the event and 20s after. If pre/post are given they take
    precedence over window.

    Parameters
    ----------
    time_array : array
    signal : array
    center_t : float
        Event time in seconds
    window : float or None
        Total window size in seconds, split evenly before/after center_t.
        Ignored if pre/post are given.
    pre : float or None
        Seconds before center_t to include. Defaults to window/2.
    post : float or None
        Seconds after center_t to include. Defaults to window/2.
    options : PipelineOptions, dict or None
        The pipeline's options (pipeline.py): what the window is z-scored against
        (its own baseline, where that starts and ends relative to the event, or one
        region of the recording) and whether the z-score is by mean and SD or by
        median and MAD. None: the defaults — the samples before the event, mean and SD.
    reference : (level, spread) or None
        What region_reference gave, for a caller that cuts many windows of one
        recording under zscore.reference recording_region; None: worked out here.

    Returns
    -------
    (time segment, z-scored signal)
    """
    seg_x, seg_y = window_around(time_array, signal, center_t, window, pre, post)
    if seg_y.size == 0:                       # nothing in the window (an event past the recording's end): no statistics to take
        return seg_x, np.zeros_like(seg_y)

    # Baseline is the pre-event portion — the part of the window that
    # actually precedes the event, not just "the first half of the segment"
    # (those differ once pre != post).
    options = pipeline.PipelineOptions.from_dict(options)
    if uses_region(options):
        level, spread = region_reference(time_array, signal, options) if reference is None else reference
        return seg_x, (seg_y - level) / spread
    start, end = options["zscore.baseline_start_s"], options["zscore.baseline_end_s"]
    if start is None and end == 0.0:
        baseline_mask   = seg_x < center_t
    else:
        baseline_mask   = (seg_x < center_t + end) if start is None else ((seg_x >= center_t + start) & (seg_x < center_t + end))
    baseline_period = seg_y[baseline_mask] if baseline_mask.any() else seg_y
    mu, std = baseline_level_and_spread(baseline_period, options["zscore.statistic"])

    if _flat(baseline_period, std):
        return seg_x, np.zeros_like(seg_y)

    return seg_x, (seg_y - mu) / std


def baseline_level_and_spread(baseline, statistic="mean_sd"):
    """(level, spread) of a baseline: what a trial is z-scored against (or has subtracted). `statistic` is the pipeline option zscore.statistic: "mean_sd" (the
    mean and SD, with the few samples far from the median pulled in first: _baseline_mean_std) or "median_mad" (the median and 1.4826 x the median absolute
    deviation). The single-recording z-score and the group analysis take it from here, so they cannot disagree."""
    if statistic == "median_mad":
        level = np.median(baseline)
        return level, 1.4826 * np.median(np.abs(baseline - level))
    return _baseline_mean_std(baseline)


def _baseline_mean_std(baseline, n_robust_sd=BASELINE_ROBUST_SD):
    """
    Mean and SD of a baseline window, protected from artefact samples.

    Samples further than `n_robust_sd` robust standard deviations (1.4826 x
    the median absolute deviation) from the baseline's median are pulled in
    to that limit before the mean and SD are taken, so a brief motion spike
    inside the baseline can't inflate the SD and shrink every z-score in the
    trial. The limit is relative to the baseline's own spread, so the result
    is the same whatever units the signal is in, and only the baseline
    statistics are treated this way — the samples being scored are never
    altered, so a large real response keeps its real height.
    """
    med = np.median(baseline)
    robust_sd = 1.4826 * np.median(np.abs(baseline - med))
    if robust_sd > 0:
        baseline = np.clip(baseline, med - n_robust_sd * robust_sd, med + n_robust_sd * robust_sd)
    return np.mean(baseline), np.std(baseline)


def bin_for_heatmap(z_seg, num_bins=300):
    """
    Bin a signal into equal segments for heatmap plotting.

    Parameters
    ----------
    z_seg : array
    num_bins : int

    Returns
    -------
    array
        Binned signal
    """
    if z_seg is None or len(z_seg) == 0:
        return np.zeros(num_bins)
    z_seg = as_float64(z_seg)
    bin_edges = np.linspace(0, len(z_seg), num_bins + 1).astype(int)
    return np.array([np.mean(z_seg[bin_edges[i]:bin_edges[i+1]]) for i in range(num_bins)])
