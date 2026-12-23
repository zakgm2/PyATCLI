"""
analysis/event_peth.py
------------------------
Stacked-heatmap + trial-average PETH (GuPPy-style): align every
occurrence of one event type into a trial x time matrix, then group
stats (mean/SEM), AUC, and peak/latency/mean-time-bins over that matrix
or an arbitrary subset of its rows (e.g. Event PETH's currently-checked
trials). compute_auc_matrix lives here rather than in auc.py because its
whole shape (per_trial/group over a trial_matrix) only exists in this
stacked-trials context — it delegates to auc.py's compute_auc_from_trace
for the actual per-row integration rather than duplicating it.
"""

import numpy as np
import pandas as pd

from .. import pipeline
from ..numeric import as_float64
from ..progress import Plan
from .zscore_peth import get_zscore_slice, region_reference, uses_region
from .auc import compute_auc_from_trace
from .timewise import (TimeTests, auto_consecutive_s, bootstrap_method_text, bootstrap_periods, cluster_method_text, cluster_test, least_units,
                       periods_text)

TIME_TEST_COLUMNS = ("procedure", "unit_kind", "n", "n_arrangements", "p_smallest", "n_periods", "periods")
TIME_CLUSTER_COLUMNS = ("start_s", "end_s", "sign", "mass", "p", "significant")
TIME_BAND_COLUMNS = ("time_from_event_s", "mean", "lower", "upper", "excludes_zero", "sustained")


def compute_group_stats(trial_matrix):
    """
    Mean + SEM across trials (rows) of an already-built trial x time
    matrix (see compute_event_zscore_peth) — the same formula that
    function uses internally for its own full-trial-set mean_trace/
    sem_trace, exposed separately so a caller needing it for an arbitrary
    subset of trials (e.g. Event PETH's currently-checked trials, not
    necessarily every trial compute_event_zscore_peth originally computed)
    doesn't have to re-derive the formula.

    Parameters
    ----------
    trial_matrix : array, shape (n_trials, n_samples)

    Returns
    -------
    (mean_trace, sem_trace) : both array, shape (n_samples,). sem_trace
        is all zeros if trial_matrix has fewer than 2 rows (ddof=1 SEM is
        undefined below 2 samples) — matches compute_event_zscore_peth's
        own zero-trials/one-trial handling. mean_trace is all zeros for
        0 rows (nothing to average).
    """
    trial_matrix = as_float64(trial_matrix)
    n = trial_matrix.shape[0]
    if n == 0:
        return np.zeros(trial_matrix.shape[1]), np.zeros(trial_matrix.shape[1])
    mean_trace = trial_matrix.mean(axis=0)
    if n > 1:
        sem_trace = trial_matrix.std(axis=0, ddof=1) / np.sqrt(n)
    else:
        sem_trace = np.zeros_like(mean_trace)
    return mean_trace, sem_trace


def compute_event_zscore_peth(time_array, signal, event_times, pre, post, num_bins=300, progress=None, options=None):
    """
    Z-score and align every occurrence of one event type into a
    trial x time matrix, for a stacked-heatmap + trial-average PETH view
    (GuPPy-style) rather than a single click-triggered PETH.

    Each trial is z-scored independently against its own pre-event
    baseline (see get_zscore_slice) — that's what makes a trial's
    response comparable regardless of the signal's absolute level at
    that point in the recording. Trials are then resampled onto one
    shared relative-time axis (num_bins points spanning -pre..+post) so
    they can be stacked into a single matrix despite each trial's raw
    segment having a slightly different sample count from indexing
    rounding.

    Parameters
    ----------
    time_array : array
    signal : array
    event_times : list of float
        Timestamps (same units as time_array) for every occurrence of
        the event being analyzed.
    pre, post : float
        Seconds before/after each event to include.
    num_bins : int
        Number of points each trial is resampled to.
    progress : None, True or callable(fraction, message)
        Progress reporting, one tick per event; see PyATCLI.progress.
    options : PipelineOptions, dict or None
        The pipeline's options (pipeline.py): the baseline each trial is z-scored
        against (see get_zscore_slice). None: the defaults.

    Returns
    -------
    dict with:
        time_axis : array, shape (num_bins,) — relative time, -pre..+post
        trial_matrix : array, shape (n_valid_trials, num_bins)
        trial_event_times : list of the event_times that produced a
            usable trial (too-short/edge-of-recording events are skipped)
        mean_trace : array, shape (num_bins,)
        sem_trace : array, shape (num_bins,) — standard error of the mean
            across trials, zero if fewer than 2 trials
    """
    time_array = as_float64(time_array)
    signal = as_float64(signal)
    time_axis = np.linspace(-pre, post, num_bins)
    rows = []
    valid_times = []
    reference = region_reference(time_array, signal, options)                  # (once: one region serves every event)
    for t in Plan(progress, [("Aligning trials", 1)]).track("Aligning trials", event_times):
        seg_x, seg_z = get_zscore_slice(time_array, signal, t, pre=pre, post=post, options=options, reference=reference)
        if seg_x is None or len(seg_x) < 2:
            continue
        rel_x = seg_x - t
        rows.append(np.interp(time_axis, rel_x, seg_z))
        valid_times.append(t)

    if not rows:
        empty = np.zeros(num_bins)
        return {
            "time_axis": time_axis, "trial_matrix": np.zeros((0, num_bins)),
            "trial_event_times": [], "mean_trace": empty, "sem_trace": empty,
        }

    trial_matrix = np.array(rows)
    mean_trace, sem_trace = compute_group_stats(trial_matrix)

    return {
        "time_axis": time_axis, "trial_matrix": trial_matrix,
        "trial_event_times": valid_times, "mean_trace": mean_trace, "sem_trace": sem_trace,
    }


def compute_auc_matrix(time_axis, trial_matrix):
    """
    Per-trial + group (mean-trace) AUC for an already-built trial x time
    matrix (see compute_event_zscore_peth) — lets Event PETH compute its
    group stat and per-trial list in one call over whichever subset of
    trials is currently relevant, without re-deriving the trapezoidal/
    clip logic per caller.

    Parameters
    ----------
    time_axis : array, shape (num_bins,)
    trial_matrix : array, shape (n_trials, num_bins)

    Returns
    -------
    dict with:
        per_trial : list of dict (one per row of trial_matrix, same
            order), each {"total_auc", "positive_auc", "negative_auc"}
        group : dict, same three keys, computed on trial_matrix's
            mean(axis=0) — all zero if trial_matrix has 0 rows
    """
    time_axis = as_float64(time_axis)
    trial_matrix = as_float64(trial_matrix)
    per_trial = [compute_auc_from_trace(time_axis, row) for row in trial_matrix]
    if trial_matrix.shape[0] > 0:
        group = compute_auc_from_trace(time_axis, trial_matrix.mean(axis=0))
    else:
        group = {"total_auc": 0.0, "positive_auc": 0.0, "negative_auc": 0.0}
    return {"per_trial": per_trial, "group": group}


SLIVER_S = 1e-9                                       # a bin narrower than this is rounding error, not a bin


def _mean_time_bins(rel_x, y, post, bin_width):
    """Post-event window [0, post] divided into bin_width-second chunks
    (the last bin is truncated, not dropped, if post isn't evenly
    divisible by bin_width). rel_x is already relative to the event
    (0 = event time).

    Returns
    -------
    list of dict, each {"bin_start", "bin_end", "mean"} — empty if
    post <= 0, bin_width <= 0, or there are no rel_x >= 0 samples.
    """
    if post <= 0 or bin_width <= 0:
        return []
    bins = []
    edge = 0.0
    while edge < post - SLIVER_S:
        bin_end = edge + bin_width
        if bin_end > post - SLIVER_S:                 # the last bin ends at `post`; adding up the widths can fall a hair short of it
            bin_end = post                            # (0.05 s six times over 6 s is 5.999999999999999), which would leave an empty sliver bin
        mask = (rel_x >= edge) & (rel_x < bin_end)
        mean_val = float(np.mean(y[mask])) if mask.any() else float("nan")
        bins.append({"bin_start": edge, "bin_end": bin_end, "mean": mean_val})
        edge = bin_end
    return bins


def bin_ranges(edges):
    """The names of mean-time bins as "start-end" in seconds ("0.0-1.0", "1.0-2.0", ...), for `edges` (the `mean_bins` of
    compute_peri_event_from_trace: dicts with "bin_start" and "bin_end"). Each edge is written as it is with the fewest decimals
    (at least one), so bins of a second are "0.0-1.0" as they always were, bins of 0.05 s are "0.00-0.05", "0.05-0.10" (not "0.0-0.1"
    over and over), and no two bins share a name: a table cannot have two columns of one name, and a result with a column per bin has
    one per name."""
    pairs = [(float(b["bin_start"]), float(b["bin_end"])) for b in edges]
    labels = []
    for decimals in range(1, 10):
        labels = [f"{a:.{decimals}f}-{z:.{decimals}f}" for a, z in pairs]
        exact = decimals >= 6 or all(abs(round(v, decimals) - v) < 1e-9 for pair in pairs for v in pair)
        if exact and len(set(labels)) == len(labels):
            break
    return labels


def compute_peri_event_from_trace(rel_x, y, post, bin_width=1.0):
    """
    Peak amplitude, time-to-peak (latency), and mean-time-bins from an
    already-extracted, already-relative-to-event trace (0 = event time).

    Peak amplitude/latency are deliberately post-event only (rel_x >= 0)
    — a pre-event sample can't be a response to the event. Uses the same
    signed argmax(|y|) convention peth.py's own single-click peak-Z stat
    already uses, rather than a plain positive-only max, so "peak" can
    correctly capture a strong inhibitory (negative-going) response too.

    Parameters
    ----------
    rel_x : array
        Time relative to the event (seconds), 0 = event time.
    y : array
        Signal values aligned to rel_x.
    post : float
        Seconds after the event covered by rel_x/y — bounds the
        mean-time-bins range and is passed separately (rather than
        inferred from rel_x.max()) so a caller with a fixed window size
        (e.g. Event PETH, same post for every trial) gets identical bin
        edges across trials even if a particular trial's samples don't
        quite reach the nominal edge.
    bin_width : float
        Width of each mean-time-bin, in seconds.

    Returns
    -------
    dict with peak_amplitude, latency (both float — 0.0 if no post-event
    samples exist) and mean_bins (list of dict, see _mean_time_bins).
    """
    rel_x = as_float64(rel_x)
    y = as_float64(y)
    mask = rel_x >= 0
    if not mask.any():
        peak_amplitude, latency = 0.0, 0.0
    else:
        rx, ry = rel_x[mask], y[mask]
        idx = int(np.argmax(np.abs(ry)))
        peak_amplitude, latency = float(ry[idx]), float(rx[idx])
    return {
        "peak_amplitude": peak_amplitude,
        "latency": latency,
        "mean_bins": _mean_time_bins(rel_x, y, post, bin_width),
    }


def compute_peri_event_matrix(time_axis, trial_matrix, post, bin_width=1.0):
    """
    Per-trial + group (mean-trace) peak amplitude / time-to-peak /
    mean-time-bins for an already-built trial x time matrix (see
    compute_event_zscore_peth) — mirrors compute_auc_matrix exactly, so
    Event PETH can compute both AUC and these stats the same way.

    Parameters
    ----------
    time_axis : array, shape (num_bins,)
        Already relative to the event (-pre..+post), per
        compute_event_zscore_peth's convention.
    trial_matrix : array, shape (n_trials, num_bins)
    post : float
        Seconds after the event covered by time_axis.
    bin_width : float
        Width of each mean-time-bin, in seconds.

    Returns
    -------
    dict with:
        per_trial : list of dict (one per row of trial_matrix, same
            order), each {"peak_amplitude", "latency", "mean_bins"}
        group : dict, same shape, computed on trial_matrix's
            mean(axis=0) — peak/latency 0.0 and mean_bins empty if
            trial_matrix has 0 rows
    """
    time_axis = as_float64(time_axis)
    trial_matrix = as_float64(trial_matrix)
    per_trial = [compute_peri_event_from_trace(time_axis, row, post, bin_width)
                 for row in trial_matrix]
    if trial_matrix.shape[0] > 0:
        group = compute_peri_event_from_trace(time_axis, trial_matrix.mean(axis=0), post, bin_width)
    else:
        group = {"peak_amplitude": 0.0, "latency": 0.0, "mean_bins": []}
    return {"per_trial": per_trial, "group": group}


def event_time_tests(time_axis, trial_matrix, pre, settings, alpha=0.05, options=None):
    """
    The time-resolved tests of an Event PETH: where the mean of the trials differs from zero, at the times outside the baseline each trial was z-scored
    against (analysis/timewise.py).

    Parameters
    ----------
    time_axis, trial_matrix : arrays
        As compute_event_zscore_peth gives them; the rows are the trials to count.
    pre : float
        The window's seconds before the event.
    settings : timewise.TimeTests or dict
        Which tests, and how.
    alpha : float
        Clusters with p below it count; the bootstrap interval is a 1 - alpha one.
    options : PipelineOptions, dict or None
        The pipeline's options: the z-score baseline, and the filtering the consecutive threshold follows. None: the defaults.

    Returns
    -------
    dict with
        tables          {"time_tests", and "time_clusters" for a cluster test, "time_band" for a bootstrap interval}, as DataFrames
        clusters        every cluster of the cluster test, each with "significant"
        band            what bootstrap_periods gave, or None
        summary         {"time_significant_clusters", "time_sustained_periods" (those that apply), "time_methods"}
        notes           what could not be done, in words
        consecutive_s   the threshold of the bootstrap periods, or None without a bootstrap
    Everything is empty if the settings ask for no test. ValueError, in words, for settings or an alpha that cannot be used.
    """
    settings = settings if isinstance(settings, TimeTests) else TimeTests.from_dict(settings)
    out = {"tables": {}, "clusters": [], "band": None, "summary": {}, "notes": [], "consecutive_s": None}
    if not settings.on:
        return out
    wrong = settings.problems()
    if not 0 < alpha < 1:
        wrong.append("time_alpha must be between 0 and 1.")
    if wrong:
        raise ValueError(" ".join(wrong))
    axis = as_float64(time_axis)
    trials = as_float64(trial_matrix).reshape(-1, len(axis))
    options = pipeline.PipelineOptions.from_dict(options)
    if uses_region(options):                                                  # no part of the window is the baseline: every time is tested
        tested = np.ones(len(axis), dtype=bool)
        where = "at every time of the window (the z-score is against a baseline region of the recording)"
    else:
        start, end = options["zscore.baseline_start_s"], options["zscore.baseline_end_s"]
        start = -pre if start is None else start
        tested = (axis < start - 1e-9) | (axis >= end - 1e-9)            # (the baseline ends just before `end`: get_zscore_slice)
        where = f"at the times outside the z-score baseline ({start:g} to {end:g} s)"
    n = len(trials)
    rows, notes, summary = [], out["notes"], out["summary"]
    said = [f"Where the mean response differed from zero was examined {where}, with trials as the units"]
    if settings.cluster:
        result = cluster_test(trials, axis, tested=tested, cluster_p=settings.cluster_p, permutations=settings.permutations, seed=settings.seed) \
            if n else {"clusters": [], "n_arrangements": 0, "p_smallest": [float("nan")], "tested_members": [False]}
        out["clusters"] = [dict(c, significant=bool(c["p"] < alpha)) for c in result["clusters"]]
        found = [c for c in out["clusters"] if c["significant"]]
        smallest = result["p_smallest"][0]
        rows.append(["cluster permutation", "trial", n, result["n_arrangements"], smallest, len(found), periods_text(found)])
        out["tables"]["time_clusters"] = pd.DataFrame([[c[name] for name in TIME_CLUSTER_COLUMNS] for c in out["clusters"]],
                                                      columns=list(TIME_CLUSTER_COLUMNS))
        summary["time_significant_clusters"] = len(found)
        said.append(f"by {cluster_method_text(settings)}, a rearrangement flipping the signs of whole trials (significant: p < {alpha:g})")
        if not result["tested_members"][0]:
            notes.append(f"time-resolved: {n} checked trial(s) are too few for a cluster test")
        elif smallest >= alpha:
            notes.append(f"time-resolved: with {n} trials the cluster test cannot go below p = {smallest:.3g}, so nothing can pass {alpha:g}")
    if settings.bootstrap:
        consecutive = settings.consecutive_s
        if consecutive is None:
            consecutive = auto_consecutive_s(options["smoothing.window_s"], options["denoise.cutoff_hz"] if options["denoise.enabled"] else None)
        out["consecutive_s"] = float(consecutive)
        band = bootstrap_periods(trials, axis, tested=tested, alpha=alpha, resamples=settings.resamples, consecutive_s=consecutive, seed=settings.seed) \
            if n else None
        out["band"] = band
        rows.append(["bootstrap", "trial", n, settings.resamples if band else 0, float("nan"), len(band["periods"]) if band else 0,
                     periods_text(band["periods"]) if band else ""])
        if band:
            out["tables"]["time_band"] = pd.DataFrame({"time_from_event_s": axis, "mean": band["mean"], "lower": band["lower"], "upper": band["upper"],
                                                       "excludes_zero": band["excludes_zero"], "sustained": band["sustained"]})
        else:
            notes.append(f"time-resolved: no bootstrap interval from fewer than {least_units(alpha)} trials (there are {n})")
        summary["time_sustained_periods"] = len(band["periods"]) if band else 0
        said.append(f"{'and ' if settings.cluster else 'by '}{bootstrap_method_text(settings, alpha, consecutive)}")
    out["tables"] = {"time_tests": pd.DataFrame(rows, columns=list(TIME_TEST_COLUMNS)), **out["tables"]}
    summary["time_methods"] = ", ".join(said) + "."
    return out
