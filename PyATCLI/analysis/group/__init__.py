"""
analysis/group.py
-----------------
Group analysis across recordings ("Hypothesis Testing" in PyAT): the same
event-locked responses measured in every recording of a group, reduced to a few
numbers per trial, and compared with a linear mixed-effects model.

What is analysed
    Every recording belongs to a subject (an animal). In the plain design each subject
    has one recording; a study can also record the same animals several times (sessions)
    and under several conditions or in several places (named factors): design.py. The
    variables are event markers (lever presses, notes, ...); a trial is one occurrence
    of a marker, taken from the recording exactly as the single-recording Event PETH
    takes it. Each trial
    is a window around its event: [-pre, +post] seconds. Inside it, a baseline
    window and a response window (both in seconds relative to the event) define
    the numbers computed per trial:

        auc      area under the baseline-corrected trace across the response window
        peak     baseline-corrected value at the peak in the response window
                 (peak_direction: "positive", "negative", or "absolute" = the largest
                 deflection either way, signed, as the single-recording Event PETH does)
        mean     mean of the baseline-corrected trace across the response window
        latency  seconds from the event to the peak
        decay    seconds from the peak until the trace has fallen to
                 `decay_fraction` of the peak (0.5 = half-decay time); looked for from
                 the peak to the end of the trial window, empty if it never falls that far

    "Baseline-corrected" is set by `signal`: "dff" subtracts the baseline window's
    mean from the trial's dF/F; "zscore" also divides by the baseline's SD. The signal is
    first smoothed with a moving average of `smooth_seconds`, as Event PETH does.

How it is analysed (stats.py)
    Each measure is analysed on its own. With two or more markers: a linear mixed-effects
    model, measure ~ marker, with a random intercept for subject and a random intercept for
    each subject x marker cell. The cell term matters: trials of one subject and marker
    share a cell-level effect (and neighbouring trials share signal), and without it the
    test treats every trial as independent evidence about the marker difference, which gives
    false positives far above the nominal rate (65-93% of runs at a nominal 5% in the simulations
    described in stats.py).
    p-values use t / F with subject-based degrees of freedom (n_subjects - 1 for a contrast,
    like a paired test), then all pairwise comparisons between markers are corrected for
    multiple comparisons. With one marker there is nothing to compare it with: AUC and mean
    amplitude are tested against zero (the baseline-corrected trace has mean zero without a
    response); the peak, latency and decay time, which are extreme-value or timing statistics
    with no zero to compare against, are reported as estimates with intervals only. Every
    analysis is repeated on subject x marker means as a check that does not rely on trials
    being independent.

    With factors, every combination of their levels (a "cell", such as "sucrose, NaC") is
    analysed in this way on its own; nothing is pooled across cells. A subject's sessions in a
    cell are pooled there: all its trials count as that subject's, and the tests count subjects.
    The levels of one factor (`compare`) can be compared with each other, within each animal
    (its sessions are the observations) and across animals, and sessions are compared with
    each other: compare.py.

    On request (`time_tests`) the mean traces are also tested point by point: where a response
    differs from its baseline, and where the levels of `compare` differ from each other
    (cluster-based permutation, bootstrap intervals): timetests.py.

This file has the parts needed before any signal is loaded: the settings object
(GroupSpec), and checks on the design (which markers the recordings share, how many
trials each subject would contribute, whether trials overlap). trials.py slices the
trials and computes the measures; stats.py fits the models.

Defaults
    There is no formal standard for the window. The closest thing to a reference is
    TDT's own fiber photometry epoch-averaging example, which uses TRANGE = [-10, 20]
    (start, then window *duration*: -10 s to +10 s around the event) and a baseline of
    -10 to -6 s, z-scoring each trial against it. GuPPy and pMAT leave the window and
    baseline to the user. These defaults follow TDT's example; the response window is
    the whole post-event half.
"""

import math
from dataclasses import dataclass, field, fields

import numpy as np

from ...sources.processing_TDT import REGRESSION_METHODS
from ..timewise import TimeTests
from .design import (assign_sessions, cell_label, cells, design_problems, design_table, factor_levels, factor_names, is_designed, match_design,
                     read_design, recording_labels, write_design)

# (comparison_plan is brought in at the end of this file: compare.py imports the labels below.)

METRICS = ("auc", "peak", "mean", "latency", "decay")
METRIC_LABELS = {
    "auc":     "AUC",
    "peak":    "Peak amplitude",
    "mean":    "Mean amplitude",
    "latency": "Latency to peak",
    "decay":   "Decay time",
}
SIGNALS = ("dff", "zscore")
PEAK_DIRECTIONS = ("positive", "negative", "absolute")
CORRECTIONS = ("holm", "bonferroni", "fdr_bh")
CORRECTION_LABELS = {"holm": "Holm", "bonferroni": "Bonferroni", "fdr_bh": "Benjamini-Hochberg (FDR)"}

DEFAULT_PRE = 10.0
DEFAULT_POST = 10.0
DEFAULT_BASELINE = (-10.0, -6.0)
DEFAULT_RESPONSE = (0.0, 10.0)

# Below this many subjects a mixed model's estimate of how much subjects differ is unreliable;
# below the second, its Wald z p-values (no small-sample degrees of freedom) run optimistic.
MIN_SUBJECTS_RELIABLE = 6
MIN_SUBJECTS_APPROXIMATE_P = 20


@dataclass
class GroupSpec:
    """Everything the user decides for one group analysis; saved as JSON next to the results."""

    group_name: str = ""
    # [{"subject": name, "folder": path}, ...] — one entry per recording. With a design (design.py) an entry also has "factors": {name: level} and
    # "session": a whole number, and a subject can have several recordings.
    subjects: list = field(default_factory=list)
    # Marker names as PyAT lists them: a store's name plus a superscript 1 (onset) or 0 (offset),
    # or a note's own text.
    markers: list = field(default_factory=list)
    # Store renames in effect when the markers were listed ({store id: shown name}); a marker name
    # only means something together with the renames that produced it.
    store_labels: dict = field(default_factory=dict)
    pre: float = DEFAULT_PRE
    post: float = DEFAULT_POST
    baseline: tuple = DEFAULT_BASELINE
    response: tuple = DEFAULT_RESPONSE
    signal: str = "dff"
    # Moving-average smoothing of the dF/F before slicing, in seconds (0 = none); 0.5 is what the
    # single-recording Event PETH applies.
    smooth_seconds: float = 0.5
    metrics: list = field(default_factory=lambda: list(METRICS))
    peak_direction: str = "absolute"
    decay_fraction: float = 0.5
    # Multiple-comparison correction across the pairwise comparisons of one measure, and the level.
    correction: str = "holm"
    alpha: float = 0.05
    # The dF/F is recomputed for every recording with this motion-correction method.
    regression_method: str = "ols"
    # The pipeline options (pipeline.py) every recording is processed with — {option name: value}, only the ones that are not their default — on top of what each
    # recording has saved for itself (saved_state.set_pipeline); the zscore.statistic one also decides how a trial's baseline is taken. {}: each recording's own
    # saved choices, else the defaults. The smoothing and the baseline window above are the group's own; GroupSpec.from_pipeline starts them from the options.
    pipeline: dict = field(default_factory=dict)
    # A design with factors: the factor whose levels are compared with each other (compare.py), within each combination of the other factors: within each
    # animal, its sessions being the observations, and across animals. None: nothing is compared across cells.
    compare: str | None = None
    # Time-resolved tests of the mean traces (timetests.py): analysis/timewise.TimeTests as {setting: value}, only what is not its default. {}: none.
    time_tests: dict = field(default_factory=dict)

    def to_dict(self):
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.compare is None:
            del d["compare"]                                   # (a group that compares nothing is saved as it always was)
        if not self.time_tests:
            del d["time_tests"]
        else:
            d["time_tests"] = dict(self.time_tests)
        d["baseline"] = list(self.baseline)
        d["response"] = list(self.response)
        return d

    @classmethod
    def from_pipeline(cls, options, **fields):
        """A spec that processes every recording with the pipeline options `options` ({option name: value}; a ValueError says what is wrong with one), with the
        group's own smoothing window and baseline window starting from them where the options say something: smoothing.window_s is `smooth_seconds`, and
        zscore.baseline_start_s / baseline_end_s (seconds from the event) are the ends of `baseline`. What `fields` gives is used as it is."""
        from ...pipeline import PipelineOptions
        changed = PipelineOptions.from_dict(options).changed()
        fields = dict(fields)
        fields.setdefault("pipeline", dict(changed))
        if "smoothing.window_s" in changed:
            fields.setdefault("smooth_seconds", changed["smoothing.window_s"])
        first, last = DEFAULT_BASELINE
        first = changed.get("zscore.baseline_start_s", first)
        last = changed.get("zscore.baseline_end_s", last)
        if (first, last) != DEFAULT_BASELINE:
            fields.setdefault("baseline", (first, last))
        return cls(**fields)

    @classmethod
    def from_dict(cls, d):
        """Rebuilds a spec from to_dict()'s output (a JSON round trip); unknown keys are ignored."""
        known = {f.name for f in fields(cls)}
        spec = cls(**{k: v for k, v in d.items() if k in known})
        spec.baseline = tuple(spec.baseline)
        spec.response = tuple(spec.response)
        return spec

    @property
    def region_baseline(self):
        """Whether every trial is baseline-corrected against one region of its recording (the pipeline option zscore.reference recording_region) instead of
        the baseline window before it. Each recording's region is its entry's "region" ([from, to], seconds of the recording as recorded), else the one
        in `pipeline` (the same times for all), else the one saved with the recording (run.recording_regions)."""
        return isinstance(self.pipeline, dict) and self.pipeline.get("zscore.reference") == "recording_region"

    def window_problems(self):
        """Just the rules for the window around the event, its baseline and its response window."""
        out = []
        if not (_finite(self.pre) and self.pre > 0 and _finite(self.post) and self.post > 0):
            out.append("The window needs a positive number of seconds before and after the event.")
            return out
        b0, b1 = self.baseline
        if self.region_baseline:                              # (no baseline window before the events: each recording's region is the baseline)
            pass
        elif not (_finite(b0) and _finite(b1) and b0 < b1):
            out.append("The baseline window must run from an earlier to a later time.")
        elif b0 < -self.pre or b1 > 0:
            out.append(f"The baseline window must lie between -{self.pre:g} s and 0 s "
                       "(before the event, inside the window).")
        r0, r1 = self.response
        if not (_finite(r0) and _finite(r1) and r0 < r1):
            out.append("The response window must run from an earlier to a later time.")
        elif r0 < 0 or r1 > self.post:
            out.append(f"The response window must lie between 0 s and {self.post:g} s "
                       "(after the event, inside the window).")
        return out

    def problems(self):
        """Everything that makes this spec unusable, as plain sentences (empty list = fine)."""
        out = []
        if len(self.subjects) < 2:
            out.append("Pick at least two recordings: a group comparison needs more than one subject.")
        wrong = design_problems(self.subjects)
        out.extend(wrong)
        if not wrong and len(self.subjects) >= 2 and len({str(s.get("subject", "")).strip() for s in self.subjects}) < 2:
            out.append("The recordings are all of one subject: a group analysis needs at least two animals.")
        if not wrong and self.compare is not None:
            levels = factor_levels(self.subjects).get(self.compare)
            if levels is None:
                names = factor_names(self.subjects)
                out.append(f"The factor to compare, '{self.compare}', is not one of the design's factors" + (f" ({', '.join(names)})." if names else
                                                                                                         ": it has none."))
            elif len(levels) < 2:
                out.append(f"'{self.compare}' has one level only ({levels[0]}): there is nothing to compare.")

        if not self.markers:
            out.append("Pick at least one marker.")
        elif len(set(self.markers)) != len(self.markers):
            out.append("Each marker can only be picked once.")

        out.extend(self.window_problems())
        for entry in self.subjects:
            region = entry.get("region") if isinstance(entry, dict) else None
            if region is not None and not (isinstance(region, (list, tuple)) and len(region) == 2 and all(_finite(v) for v in region) and region[0] < region[1]):
                out.append(f"{entry.get('subject', '?')}: a baseline region is two times in seconds, an earlier and a later one, not {region!r}.")

        if not self.metrics:
            out.append("Pick at least one measure (AUC, peak, ...).")
        elif any(m not in METRICS for m in self.metrics):
            out.append("Unknown measure: " + ", ".join(m for m in self.metrics if m not in METRICS) + ".")
        if self.signal not in SIGNALS:
            out.append(f"Signal must be one of {', '.join(SIGNALS)}.")
        if self.peak_direction not in PEAK_DIRECTIONS:
            out.append(f"Peak direction must be one of {', '.join(PEAK_DIRECTIONS)}.")
        if not (_finite(self.decay_fraction) and 0 < self.decay_fraction < 1):
            out.append("The decay level must be between 0 and 100% of the peak.")
        if not (_finite(self.smooth_seconds) and self.smooth_seconds >= 0):
            out.append("The smoothing window must be zero (none) or a positive number of seconds.")
        if self.correction not in CORRECTIONS:
            out.append(f"Correction must be one of {', '.join(CORRECTIONS)}.")
        if not (_finite(self.alpha) and 0 < self.alpha < 1):
            out.append("The significance level must be between 0 and 1.")
        if self.regression_method not in REGRESSION_METHODS:
            out.append(f"Regression method must be one of {', '.join(REGRESSION_METHODS)}.")
        if self.time_tests:
            try:
                out.extend(TimeTests.from_dict(self.time_tests).problems())
            except (TypeError, ValueError) as e:
                out.append(f"Time tests: {e}.")
        if not isinstance(self.pipeline, dict):
            out.append("The pipeline options must be {option name: value}.")
        else:
            from ...pipeline import PipelineOptions
            try:
                PipelineOptions(self.pipeline)
            except ValueError as e:
                out.append(f"Pipeline options: {e}.")
        return out


def _finite(v):
    return isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(v)


def marker_index(scans):
    """
    Which markers the recordings have, and how many events of each.

    Parameters
    ----------
    scans : list of {"subject": str, "groups": {marker name: [event times]}, ...}, one per recording

    Returns
    -------
    {marker: {"recordings": how many recordings have it, "events": total events,
              "per_subject": {subject: events}}} — only recordings that have at least one
    event of a marker are counted for it.
    """
    index = {}
    for sc in scans:
        for name, times in sc["groups"].items():
            if len(times) == 0:
                continue
            entry = index.setdefault(name, {"recordings": 0, "events": 0, "per_subject": {}})
            entry["recordings"] += 1
            entry["events"] += len(times)
            entry["per_subject"][sc["subject"]] = entry["per_subject"].get(sc["subject"], 0) + len(times)
    return index


def common_markers(scans):
    """Marker names present (at least one event) in every one of the recordings, sorted."""
    n = len(scans)
    return sorted(name for name, e in marker_index(scans).items() if n and e["recordings"] == n)


def design_summary(scans, markers, pre, post):
    """
    How many trials each recording would contribute per marker, worked out from the event
    times alone (no signal is loaded), plus the problems worth knowing about first.

    A trial is *usable* if its whole window, [event - pre, event + post], lies inside the
    recording. Trials *overlap* when their windows share samples (events less than
    pre + post seconds apart): the same stretch of signal then enters more than one trial,
    so trials of one subject are not independent of each other.

    Parameters
    ----------
    scans : list of {"subject", "groups": {marker: [event times]}, "t_range": (first, last)
            sample time, or None if unknown}, one per recording, with "factors" and "session"
            where the design has them
    markers : list of marker names to summarise
    pre, post : float
        Seconds before and after each event.

    Returns
    -------
    dict with
        cells : {recording: {marker: {"events", "usable", "overlapping"}}}, keyed by
            design.recording_labels (the subject's name, when each has one recording);
            "overlapping" counts usable trials whose window shares samples with another
            usable trial's
        recordings : [{"label", "subject", "cell", "session"}], in the order given
        design_cells : {cell ("" without factors): {"subjects": [...], "recordings": n}}
        markers : {marker: {"events", "usable", "overlapping", "subjects_with_trials",
            "min_usable", "max_usable"}} (min/max across recordings, zeros included)
        n_subjects : number of subjects (animals)
        n_recordings : number of recordings
        warnings : list of {"level": "warning" | "info", "text": str}
    """
    span = pre + post
    labels = recording_labels(scans)
    names = factor_names(scans)
    designed = is_designed(scans)
    table = {}
    for sc, label in zip(scans, labels):
        t0, t1 = sc.get("t_range") or (-math.inf, math.inf)
        row = {}
        for m in markers:
            times = np.sort(np.asarray(sc["groups"].get(m, []), dtype=float))
            usable = times[(times - pre >= t0) & (times + post <= t1)]
            overlap = np.zeros(len(usable), dtype=bool)
            if len(usable) > 1:
                close = np.diff(usable) < span
                overlap[:-1] |= close
                overlap[1:] |= close
            row[m] = {"events": int(len(times)), "usable": int(len(usable)), "overlapping": int(overlap.sum())}
        table[label] = row
    recordings = [{"label": label, "subject": sc["subject"], "cell": cell_label(sc, names), "session": sc.get("session")}
                  for sc, label in zip(scans, labels)]
    design_cells = {}
    for r in recordings:
        entry = design_cells.setdefault(r["cell"], {"subjects": [], "recordings": 0})
        entry["recordings"] += 1
        if r["subject"] not in entry["subjects"]:
            entry["subjects"].append(r["subject"])

    per_marker = {}
    for m in markers:
        usable = [table[s][m]["usable"] for s in table]
        per_marker[m] = {
            "events": sum(table[s][m]["events"] for s in table),
            "usable": sum(usable),
            "overlapping": sum(table[s][m]["overlapping"] for s in table),
            "subjects_with_trials": len({r["subject"] for r in recordings if table[r["label"]][m]["usable"] > 0}),
            "min_usable": min(usable) if usable else 0,
            "max_usable": max(usable) if usable else 0,
        }

    warnings = []
    n_recordings = len(scans)
    n_subjects = len({sc["subject"] for sc in scans})
    for m in markers:
        info = per_marker[m]
        missing = [s for s in table if table[s][m]["usable"] == 0]
        if info["usable"] == 0:
            warnings.append({"level": "warning", "text": f"'{m}' has no usable trials in any recording."})
        elif missing:
            shown = ", ".join(missing[:4]) + (f" and {len(missing) - 4} more" if len(missing) > 4 else "")
            warnings.append({"level": "warning",
                             "text": f"'{m}': {len(missing)} of {n_recordings} {'recordings' if designed else 'subjects'} have no usable trials "
                                     f"({shown}); they will not contribute to it."})
        if info["usable"]:
            share = info["overlapping"] / info["usable"]
            if share >= 0.5:
                warnings.append({"level": "warning",
                                 "text": f"'{m}': {share:.0%} of trials share samples with another trial's window, "
                                         "so trials are not independent of each other. A shorter window reduces this."})
            elif share > 0:
                warnings.append({"level": "info",
                                 "text": f"'{m}': {share:.0%} of trials share samples with another trial's window."})
    warnings.extend(_subject_count_warnings(design_cells, n_subjects, bool(names)))
    return {"cells": table, "recordings": recordings, "design_cells": design_cells, "markers": per_marker, "n_subjects": n_subjects,
            "n_recordings": n_recordings, "warnings": warnings}


def _subject_count_warnings(design_cells, n_subjects, factored):
    """What there is to say about how few animals there are: of the whole group, or, when the cells are analysed on their own, of each cell."""
    if factored:
        counts = {cell: len(info["subjects"]) for cell, info in design_cells.items()}
        out = []
        alone = [cell for cell, n in counts.items() if n < 2]
        if alone:
            out.append({"level": "warning", "text": f"Only one subject in {'; '.join(alone)}: nothing can be tested within such a combination on "
                                                    "its own, so its numbers are descriptive."})
        few = {cell: n for cell, n in counts.items() if 2 <= n < MIN_SUBJECTS_RELIABLE}
        if few:
            out.append({"level": "warning", "text": "Few subjects (" + "; ".join(f"{cell}: {n}" for cell, n in few.items()) + "): a mixed model "
                                                    "cannot estimate how much subjects differ reliably with so few, and a test has very little power."})
        if not alone and not few and counts and min(counts.values()) < MIN_SUBJECTS_APPROXIMATE_P:
            out.append({"level": "info", "text": f"With as few as {min(counts.values())} subjects in a cell the mixed model's p-values (Wald z tests, no "
                                                 "small-sample correction) are approximate and lean optimistic."})
        return out
    if n_subjects < MIN_SUBJECTS_RELIABLE:
        return [{"level": "warning",
                 "text": f"Only {n_subjects} subjects: a mixed model cannot estimate how much subjects "
                         "differ reliably with so few."}]
    if n_subjects < MIN_SUBJECTS_APPROXIMATE_P:
        return [{"level": "info",
                 "text": f"With {n_subjects} subjects the mixed model's p-values (Wald z tests, no small-sample "
                         "correction) are approximate and lean optimistic."}]
    return []


from .compare import ALL as ALL_STRATUM, ALL_ANIMALS, comparison_plan                    # noqa: E402 - compare.py needs what is defined above
from .overlays import animal_matrix, comparison_points, recording_matrix                    # noqa: E402
