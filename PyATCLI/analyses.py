"""
analyses.py
-----------
Every analysis PyAT offers, as a function of a recording and a plain parameter dict — so the same
analysis can be run from the app, from a script (`run_analysis`), from the command line
(`python -m PyATCLI run ...`), and replayed from a provenance record (reproduce.py), and all
four give the same numbers.

    result = pl.run_analysis("event_peth", cache, {"event": "L1P¹", "pre_s": 10, "post_s": 20})
    result.tables["zscore"]        # a DataFrame
    result.parameters              # the parameters as run, defaults filled in — what a provenance record stores

`cache` is a recording as recording.py builds it (load_tdt_recording(...)["cache"], make_oxysoft_cache, ...).
Each table has the same columns, in the same order, as the CSV the app exports for that analysis, so
a script's output can be compared with an export column for column (reproduce.py does exactly that).

The analyses (describe_kinds() lists them with every parameter):

    zscore_window    z-score a window around one time (the Analysis menu's Z-Score)
    auc_window       area under the curve in a window (AUC)
    fft_window       spectrum and top peaks of a window (FFT)
    curve_fit        fit a model to the stretch between two times (Curve Fit)
    event_peth       every occurrence of one event aligned to it: trials, mean/SEM, AUC, peak, bins (Event PETH)
    event_compare    the average Z-score of several events overlaid: each one's mean/SEM trace, peak, latency, AUC, bins (Compare Events)
    peak_finder      statistically significant peaks (Find Significant Peaks)
    event_intervals  time between markers (Measure Intervals)
    process          the processed traces themselves (dF/F and the raw channels)
    recording_overview  the whole recording's traces one above another, with the Z-score of the dF/F over the whole recording (Recording Overview)

Group analysis is the one analysis that is not a function of one recording: it runs from a GroupSpec over
several (run_group_from_spec below, analysis/group/run.py's run_group_analysis, `python -m PyATCLI group`).

Not recording data: `parameters` and `summary` hold what was asked and a few numbers; the arrays are in the tables.
"""

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .analysis import (
    compute_auc_from_trace, compute_auc_matrix, compute_auc_window, compute_event_zscore_peth, compute_fft_slice,
    bin_ranges, compute_group_stats, compute_marker_intervals, compute_peri_event_from_trace, compute_peri_event_matrix,
    event_time_tests,
    DEFAULT_SHUFFLES, DEFAULT_START_BUFFER_S, find_fft_peaks, find_peak_near_events, find_significant_peaks, fit_model_to_segment,
    get_zscore_slice, holm_adjust, mean_channels, peak_scan_summary, shuffle_null_near_events,
)
from .analysis.group import GroupSpec, assign_sessions, is_designed
from .analysis.shared import smooth_for
from .analysis.timewise import CLUSTER_P, PERMUTATIONS, RESAMPLES, TimeTests
from .analysis.zscore_peth import _baseline_mean_std, zscore_options
from .analysis.group.report import trace_frame
from .analysis.group.run import GROUP_SETTINGS_FILENAME, run_group_analysis
from .markers import group_markers_by_name, pool_events
from .models import CURVE_FIT_MODELS
from .numeric import as_float64
from .progress import Plan
from .recording import normalized_signal

DEFAULT_WINDOW_S = 15.0           # the app's own default analysis window, each side of the point


class ParameterError(ValueError):
    """A parameter is missing, unknown, or has a value the analysis cannot use."""


class AnalysisError(RuntimeError):
    """The parameters were fine but the recording does not hold enough to run the analysis (a window past
    the end of the recording, an event with no usable trial, ...)."""


@dataclass
class AnalysisResult:
    kind: str
    parameters: dict
    tables: dict
    summary: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


NO_LEGACY = object()               # Param.legacy of a parameter that has always been there


@dataclass(frozen=True)
class Param:
    name: str
    type: str                       # float | int | str | bool | floats | ints | strs | markers | groups | choice
    default: object = None
    required: bool = False
    doc: str = ""
    choices: tuple = ()
    legacy: object = NO_LEGACY      # what a record made before this parameter existed meant by leaving it out (fill_legacy)


@dataclass(frozen=True)
class Analysis:
    kind: str
    summary: str
    params: tuple
    fn: object
    tables: dict = field(default_factory=dict)


_REGISTRY = {}

# What each analysis returns: its tables by name, and the columns of each that are ALWAYS there — a reader may ask for them by name and
# count on them. A table can have more columns than are listed (a column per time bin, a column per signal, columns that only some settings
# make), and more can be added at any time. Removing or renaming a listed column, or a table, breaks callers: that is a new PROTOCOL_VERSION
# (ops/__init__.py), and engine/contract.py and tests/test_engine_contract.py are what notice it.
TABLES = {
    "zscore_window": {
        "window": ["Channel", "time_from_center_s", "z_score"],
        "peaks": ["Channel", "Peak Z-score", "Peak time from center (s)"],
    },
    "auc_window": {
        "auc": ["Channel", "Total AUC", "Positive AUC", "Negative AUC", "Window Pre (s)", "Window Post (s)"],
        "window": ["Channel", "time_from_center_s", "value"],
    },
    "fft_window": {
        "peaks": ["Channel", "Peak Rank", "Frequency (Hz)", "BPM", "Power"],
        "spectrum": ["Channel", "frequency_hz", "power"],
    },
    "curve_fit": {
        "fit": ["Channel", "Model", "Parameter", "Value", "R2", "t1 (s)", "t2 (s)", "dt (s)"],
        "curve": ["Channel", "Model", "time_s", "value", "fit"],
        "context": ["Channel", "time_s", "value"],
    },
    "event_peth": {
        "zscore": ["time_from_event_s", "z_score"],
        "mean_sem": ["time_from_event_s", "mean", "sem"],
        "trials": ["Trial", "Trial Event Time (s)", "time_from_event_s", "z_score"],
        "auc": ["Trial", "Trial Event Time (s)", "Total AUC", "Positive AUC", "Negative AUC", "Checked"],
        "peak": ["Trial", "Trial Event Time (s)", "Peak Amplitude", "Time-to-Peak (s)", "Checked"],
        "bins": ["Trial", "Trial Event Time (s)", "Checked"],                       # (and a "Bin a-bs Mean" column per time bin)
        "time_tests": ["procedure", "unit_kind", "n", "n_arrangements", "p_smallest", "n_periods", "periods"],   # (these three with time_cluster / time_bootstrap)
        "time_clusters": ["start_s", "end_s", "sign", "mass", "p", "significant"],
        "time_band": ["time_from_event_s", "mean", "lower", "upper", "excludes_zero", "sustained"],
    },
    "event_compare": {
        "traces": ["Event", "time_from_event_s", "mean", "sem", "n"],
        "summary": ["Event", "Occurrences", "Trials", "Peak Amplitude", "Time-to-Peak (s)", "Total AUC", "Positive AUC", "Negative AUC"],  # (and a "Bin a-bs Mean" column per time bin)
    },
    "peak_finder": {                                                                 # which tables there are depends on `scope`
        "peaks": ["time_s", "z_score", "kind"],                                      # whole
        "alignment": ["Event Time (s)", "Found", "Latency (s)", "Z-score"],          # one_event, all_same_name, scan_all
        "scan": ["Event", "Occurrences", "Found", "Hit Rate", "Avg Z (found only)"],  # scan_all
    },
    "event_intervals": {
        "intervals": ["time_s", "store", "label", "phase", "dt_since_prev_same_store_s", "dt_since_prev_any_s"],
    },
    "recording_overview": {
        "overview": ["time_s"],                                       # (and a column per panel: Control, Signal, Control Fit, Z-Score, dF/F for TDT)
    },
    "process": {
        "trace": ["time_s"],                                                         # (and a column per signal)
    },
}


# What else the library writes as tables, besides an analysis's own: a group analysis's folder and an Export View's data. Declared like TABLES
# (the columns that are always there) and, for a folder, the file each table is written to; in the engine's contract (engine/contract.py) too.
VIEW_TABLES = {
    "data": [],                          # the x column (time_s for a TDT or Oxysoft recording), then a column per trace
    "markers": ["label", "color"],       # (and the x column first); only when there are markers in view
}


def describe_outputs():
    """{name: {"summary", "tables": {table: [the columns that are always there]}, "files": {table or role: file name in the folder}}} for what
    is written besides an analysis's tables: "group_analysis" (a group's results folder) and "view" (an Export View's tables)."""
    from .analysis.group.report import GROUP_TABLES, NOTES_FILENAME, REPORT_FILENAME, TABLE_FILES

    return {
        GROUP_KIND: {"summary": "a group analysis's results folder: every table as a CSV beside the settings it was run from, a report and its notes",
                     "tables": {name: list(cols) for name, cols in GROUP_TABLES.items()},
                     "files": {**TABLE_FILES, "settings": GROUP_SETTINGS_FILENAME, "report": REPORT_FILENAME, "notes": NOTES_FILENAME}},
        VIEW_KIND: {"summary": "an Export View's numbers: every sample in view, and the markers in view",
                    "tables": {name: list(cols) for name, cols in VIEW_TABLES.items()}, "files": {}},
    }


def analysis(kind, summary, params):
    def register(fn):
        _REGISTRY[kind] = Analysis(kind, summary, tuple(params), fn, {name: tuple(cols) for name, cols in TABLES.get(kind, {}).items()})
        return fn
    return register


def kinds():
    """The analyses that can be run, in the order they are listed above."""
    return tuple(_REGISTRY)


def describe_kinds():
    """{kind: {"summary", "parameters": [{"name", "type", "default", "required", "doc", "choices"}], "tables": {name: [the columns that are
    always there]}} — for help text, documentation and the engine's contract (engine/contract.py)."""
    return {
        k: {"summary": a.summary, "parameters": [
            {"name": p.name, "type": p.type, "default": p.default, "required": p.required, "doc": p.doc,
             "choices": list(p.choices)} for p in a.params],
            "tables": {name: list(cols) for name, cols in a.tables.items()}}
        for k, a in _REGISTRY.items()
    }


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def _coerce(p, value):
    try:
        if p.type == "float":
            v = float(value)
            if not math.isfinite(v):
                raise ValueError("not finite")
            return v
        if p.type == "int":
            if isinstance(value, float) and not value.is_integer():
                raise ValueError("not a whole number")
            return int(value)
        if p.type == "bool":
            if isinstance(value, str):
                if value.lower() in ("true", "yes", "1", "on"):
                    return True
                if value.lower() in ("false", "no", "0", "off"):
                    return False
                raise ValueError("not true/false")
            return bool(value)
        if p.type == "str":
            return str(value)
        if p.type == "floats":
            if isinstance(value, str):
                value = [v for v in re.split(r"[,\s]+", value.strip()) if v]
            vals = [float(v) for v in value]
            if not all(math.isfinite(v) for v in vals):
                raise ValueError("not finite")
            return vals
        if p.type == "groups":
            return {str(k): [float(t) for t in v] for k, v in dict(value).items()}
        if p.type == "markers":
            marks = [dict(m) for m in value]
            for m in marks:
                m["time"] = float(m["time"])
            return marks
        if p.type == "ints":
            if isinstance(value, str):
                value = [v for v in re.split(r"[,\s]+", value.strip()) if v]
            return [int(v) for v in value]
        if p.type == "strs":                      # names, which can hold commas: a list, or one name as plain text (never split)
            if isinstance(value, str):
                value = [value]
            return [str(v) for v in value]
        if p.type == "choice":
            if value not in p.choices:
                raise ValueError(f"must be one of {', '.join(map(str, p.choices))}")
            return value
    except (TypeError, ValueError) as e:
        raise ParameterError(f"{p.name}: {e} (got {value!r})") from None
    raise ParameterError(f"{p.name}: unknown parameter type {p.type}")


def normalize_parameters(kind, parameters=None):
    """`parameters` checked against the analysis's parameter list, with defaults filled in. Raises
    ParameterError for a missing required parameter, an unknown name or a bad value."""
    if kind not in _REGISTRY:
        raise ParameterError(f"Unknown analysis {kind!r}; expected one of {', '.join(_REGISTRY)}")
    spec = {p.name: p for p in _REGISTRY[kind].params}
    given = dict(parameters or {})
    unknown = sorted(set(given) - set(spec))
    if unknown:
        raise ParameterError(f"{kind}: unknown parameter(s) {', '.join(unknown)}; valid: {', '.join(spec)}")
    out = {}
    for name, p in spec.items():
        if name in given and given[name] is not None:
            out[name] = _coerce(p, given[name])
        elif p.required:
            raise ParameterError(f"{kind}: {name} is required ({p.doc})")
        else:
            out[name] = p.default
    return out


def fill_legacy(kind, parameters):
    """`parameters` from a record, with each parameter the record lacks that was added after it was written set to the
    value that means what the analysis did then (Param.legacy), not to today's default. A record stores every parameter
    of the run, so a missing one means a newer library has it: replaying with the new default would not repeat the run."""
    out = dict(parameters or {})
    if kind in _REGISTRY:
        for p in _REGISTRY[kind].params:
            if p.name not in out and p.legacy is not NO_LEGACY:
                out[p.name] = p.legacy
    return out


def run_analysis(kind, cache, parameters=None, *, store_labels=None, progress=None):
    """Runs one analysis. `cache` is a recording (see the module docstring);
    `store_labels` the store renames in effect, for analyses that name events. Returns an AnalysisResult."""
    p = normalize_parameters(kind, parameters)
    ctx = _Context(cache, store_labels or {}, progress)
    tables, summary, notes = _REGISTRY[kind].fn(ctx, p)
    p.update(ctx.resolved)                  # what the analysis looked up (event times, markers): the record is self-sufficient
    result = AnalysisResult(kind, p, tables, summary, notes)
    return result


@dataclass
class _Context:
    cache: object
    store_labels: dict
    progress: object
    resolved: dict = field(default_factory=dict)      # parameters an analysis fills in from the recording


# ---------------------------------------------------------------------------
# What an analysis looks at
# ---------------------------------------------------------------------------

def signal_channels(cache, signal=None):
    """The (label, y) traces the click-triggered analyses work on: Oxysoft's mean O2Hb / HHb (/ tHb); for a TDT
    recording the one signal named by `signal` (a key of cache["signals"], default the first); for a recording
    with only a corrected trace, that; for a generic table its first column."""
    if cache.get("source") == "Oxysoft":
        out = [("Mean O2Hb", mean_channels(cache["o2hb"])), ("Mean HHb", mean_channels(cache["hhb"]))]
        if "thb" in cache:
            out.append(("Mean tHb", mean_channels(cache["thb"])))
        return out
    if "corr" in cache or "raw" in cache or cache.get("signals"):
        signals = cache.get("signals")
        if signals:
            key = signal if signal in signals else next(iter(signals))
            return [(signals[key]["label"], signals[key]["y"])]
        return [("dF/F (corrected)", cache["corr"] if "corr" in cache else cache["raw"])]
    return [("Signal", next(iter(cache["y_columns"].values())))]


def _frame(columns, rows):
    return pd.DataFrame(rows, columns=columns)


_SIGNAL = Param("signal", "str", "normalized", doc="which of the recording's signals (TDT: normalized, main_driver, isosbestic)")
_PRE = Param("pre_s", "float", DEFAULT_WINDOW_S, doc="seconds before the point")
_POST = Param("post_s", "float", DEFAULT_WINDOW_S, doc="seconds after the point")


# ---------------------------------------------------------------------------
# Click-triggered window analyses
# ---------------------------------------------------------------------------

@analysis("zscore_window", "z-score a window around one time against its own pre-event baseline",
          [Param("center_s", "float", required=True, doc="the time the window is centred on"), _PRE, _POST, _SIGNAL])
def _zscore_window(ctx, p):
    cache, center = ctx.cache, p["center_s"]
    x = cache["x"]
    rows, peaks, notes = [], [], []
    for label, y in signal_channels(cache, p["signal"]):
        slice_x, z = get_zscore_slice(x, smooth_for(cache, y), center, pre=p["pre_s"], post=p["post_s"], options=zscore_options(cache))
        if z is None or len(z) == 0:
            notes.append(f"{label}: no samples in this window")
            continue
        i = int(np.argmax(np.abs(z)))
        peaks.append([label, float(z[i]), float(slice_x[i] - center)])
        rows += [[label, float(t - center), float(v)] for t, v in zip(slice_x, z)]
    if not peaks:
        raise AnalysisError("Not enough data in this window to compute a Z-score.")
    tables = {"window": _frame(["Channel", "time_from_center_s", "z_score"], rows),
              "peaks": _frame(["Channel", "Peak Z-score", "Peak time from center (s)"], peaks)}
    return tables, {"peak_z": {r[0]: r[1] for r in peaks}}, notes


@analysis("auc_window", "area under the curve in a window, split by sign",
          [Param("center_s", "float", required=True, doc="the time the window is centred on"), _PRE, _POST, _SIGNAL])
def _auc_window(ctx, p):
    cache, center = ctx.cache, p["center_s"]
    rows, window = [], []
    for label, y in signal_channels(cache, p["signal"]):
        r = compute_auc_window(cache["x"], y, center, p["pre_s"], p["post_s"])
        rows.append([label, r["total_auc"], r["positive_auc"], r["negative_auc"], p["pre_s"], p["post_s"]])
        window += [[label, float(t - center), float(v)] for t, v in zip(r["seg_x"], r["seg_y"])]
    tables = {"auc": _frame(["Channel", "Total AUC", "Positive AUC", "Negative AUC", "Window Pre (s)", "Window Post (s)"], rows),
              "window": _frame(["Channel", "time_from_center_s", "value"], window)}
    return tables, {"total_auc": {r[0]: r[1] for r in rows}}, []


@analysis("fft_window", "power spectrum of a window (mean and linear trend removed) and its top peaks",
          [Param("center_s", "float", required=True, doc="the time the window is centred on"), _PRE, _POST, _SIGNAL])
def _fft_window(ctx, p):
    cache = ctx.cache
    peaks, spectrum = [], []
    for label, y in signal_channels(cache, p["signal"]):
        freqs, power, _, _ = compute_fft_slice(cache["x"], y, p["center_s"], cache["fs"], pre=p["pre_s"], post=p["post_s"])
        found = find_fft_peaks(freqs, power) if len(freqs) > 0 else []
        peaks += [[label, i + 1, pk["freq_hz"], pk["bpm"], pk["power"]] for i, pk in enumerate(found)]
        spectrum += [[label, float(f), float(w)] for f, w in zip(freqs, power)]
    tables = {"peaks": _frame(["Channel", "Peak Rank", "Frequency (Hz)", "BPM", "Power"], peaks),
              "spectrum": _frame(["Channel", "frequency_hz", "power"], spectrum)}
    return tables, {"n_peaks": len(peaks)}, []


def curve_model_ids():
    """{short id: registry name} for the curve-fit models, e.g. {"linear": "Linear  (y = mx + b)", ...}."""
    return {re.sub(r"[^a-z0-9]+", "_", name.split("(")[0].lower()).strip("_"): name for name in CURVE_FIT_MODELS}


def resolve_curve_model(name):
    """A curve-fit model's registry name from its registry name or short id ("exponential decay",
    "exponential_decay", "Exponential Decay" all work). Raises ParameterError for an unknown one."""
    if name in CURVE_FIT_MODELS:
        return name
    ids = curve_model_ids()
    key = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    if key in ids:
        return ids[key]
    raise ParameterError(f"model: unknown curve-fit model {name!r}; expected one of {', '.join(ids)}")


@analysis("curve_fit", "fit a model to the stretch of the signal between two times",
          [Param("t1_s", "float", required=True, doc="start of the stretch (snapped to the nearest sample)"),
           Param("t2_s", "float", required=True, doc="end of the stretch"),
           Param("model", "str", "linear", doc="one of the curve_model_ids()"), _SIGNAL,
           Param("window_s", "float", 30.0, doc="seconds of the signal around the stretch that the figure shows for context "
                                                "(the `context` table); at least 1")])
def _curve_fit(ctx, p):
    cache = ctx.cache
    model_name = resolve_curve_model(p["model"])
    model_fn, p0_fn, pnames = CURVE_FIT_MODELS[model_name]
    x = cache["x"]
    i1, i2 = sorted((int(np.argmin(np.abs(x - p["t1_s"]))), int(np.argmin(np.abs(x - p["t2_s"])))))
    t1, t2 = float(x[i1]), float(x[i2])
    # The wider view the figure shows around the stretch, as the app's Curve Fit window does: `window_s` seconds
    # centred on the stretch, never narrower than the stretch itself.
    half = max(1.0, p["window_s"]) / 2
    t_mid = (t1 + t2) / 2
    view_start = min(max(float(x[0]), t_mid - half), t1)
    view_end = max(min(float(x[-1]), t_mid + half), t2)
    w_start = int(np.searchsorted(x, view_start))
    w_end = min(int(np.searchsorted(x, view_end)), len(x) - 1)
    rows, curve, context, notes, r2s = [], [], [], [], {}
    for label, y in signal_channels(cache, p["signal"]):
        y = as_float64(y)
        x_seg, y_seg = x[i1:i2 + 1], y[i1:i2 + 1]
        if len(x_seg) < 4:
            notes.append(f"{label}: fewer than 4 samples between the two times")
            continue
        context += [[label, float(tt), float(yy)] for tt, yy in zip(x[w_start:w_end + 1], y[w_start:w_end + 1])]
        res = fit_model_to_segment(x_seg, y_seg, model_fn, p0_fn)
        if not res["success"]:
            notes.append(f"{label}: fit failed: {res['error']}")
            curve += [[label, model_name, float(tt), float(yy), float("nan")] for tt, yy in zip(x_seg, y_seg)]   # the stretch, no fit
            continue
        r2s[label] = float(res["r2"])
        rows += [[label, model_name, n, float(v), float(res["r2"]), t1, t2, t2 - t1] for n, v in zip(pnames, res["popt"])]
        curve += [[label, model_name, float(tt), float(yy), float(ff)] for tt, yy, ff in zip(x_seg, y_seg, res["y_fit"])]
    tables = {"fit": _frame(["Channel", "Model", "Parameter", "Value", "R2", "t1 (s)", "t2 (s)", "dt (s)"], rows),
              "curve": _frame(["Channel", "Model", "time_s", "value", "fit"], curve),
              "context": _frame(["Channel", "time_s", "value"], context)}
    return tables, {"r2": r2s, "model": model_name, "view": [view_start, view_end]}, notes


# ---------------------------------------------------------------------------
# Event-locked analyses
# ---------------------------------------------------------------------------

def _event_times(ctx, event, given):
    if given:
        return sorted(float(t) for t in given)
    groups = group_markers_by_name(ctx.cache, ctx.store_labels)
    if event not in groups:
        shown = ", ".join(sorted(groups)[:20]) + (" ..." if len(groups) > 20 else "")
        raise ParameterError(f"event: no event named {event!r} in this recording; it has: {shown or 'none'}")
    return groups[event]


@analysis("event_peth", "align every occurrence of one event: trials, mean/SEM, AUC, peak and time bins per trial and for the group",
          [Param("event", "str", required=True, doc="the event's name as listed (e.g. L1P¹, or a note's text); with `events`, what the average of them is called"),
           Param("pre_s", "float", DEFAULT_WINDOW_S, doc="seconds before each event"),
           Param("post_s", "float", DEFAULT_WINDOW_S, doc="seconds after each event"),
           Param("bin_s", "float", 1.0, doc="width of the post-event mean-time bins"),
           Param("selected_trials", "ints", None, doc="1-based trial numbers to include in the group statistics (default: all)"),
           Param("event_times", "floats", None, doc="use these event times instead of looking the event up (what a record stores)"),
           Param("time_cluster", "bool", False, doc="test where the mean response of the checked trials differs from zero, at the times outside the z-score "
                                                    "baseline, by cluster-based permutation (the `time_clusters` table)"),
           Param("time_bootstrap", "bool", False, doc="a bootstrap interval of the mean response of the checked trials, and the periods it stays off zero "
                                                      "(the `time_band` table)"),
           Param("time_alpha", "float", 0.05, doc="the level of those: clusters with p below it count, and the interval is a 1 - time_alpha one"),
           Param("time_cluster_p", "float", CLUSTER_P, doc="the point-wise two-sided p a time point has to pass to join a cluster"),
           Param("time_permutations", "int", PERMUTATIONS, doc="every arrangement of the trials' signs is tried where there are no more than this, "
                                                               "else this many random ones"),
           Param("time_resamples", "int", RESAMPLES, doc="bootstrap resamples"),
           Param("time_consecutive_s", "float", None, doc="how long the interval has to stay off zero (default: the longer of the smoothing window and "
                                                          "one period of the low-pass cutoff)"),
           Param("time_seed", "int", 0, doc="the seed of the random arrangements and resamples"),
           Param("events", "strs", None, doc="average these events together as one, under the name `event`: their occurrences are pooled (an instant that two "
                                             "share is one occurrence)")])
def _event_peth(ctx, p):
    cache = ctx.cache
    pre, post, bin_s = p["pre_s"], p["post_s"], max(0.01, p["bin_s"])
    if pre <= 0 or post <= 0:
        raise ParameterError("pre_s and post_s must be positive")
    time_tests, time_alpha = _time_settings(p)
    if p["events"] is not None and not p["event_times"]:           # (a record has the times: they are what is replayed)
        groups = group_markers_by_name(cache, ctx.store_labels)
        unknown = [n for n in p["events"] if n not in groups]
        if unknown or not p["events"]:
            shown = ", ".join(sorted(groups)[:20]) + (" ..." if len(groups) > 20 else "")
            raise ParameterError((f"events: no event named {unknown[0]!r} in this recording" if unknown else "events: name at least one event")
                                 + f"; it has: {shown or 'none'}")
        times = list(pool_events(groups, p["events"]))
    else:
        times = _event_times(ctx, p["event"], p["event_times"])
    ctx.resolved["event_times"] = [float(t) for t in times]
    _, _, y = normalized_signal(cache)
    clean = smooth_for(cache, y)
    res = compute_event_zscore_peth(cache["x"], clean, times, pre, post, progress=ctx.progress, options=zscore_options(cache))
    matrix, axis, trial_times = res["trial_matrix"], res["time_axis"], res["trial_event_times"]
    n_total = matrix.shape[0]
    if n_total == 0:
        raise AnalysisError(f"No usable trials for '{p['event']}' — all occurrences were too close to the "
                            "start/end of the recording for the current window.")
    wanted = p["selected_trials"]
    if wanted is None:
        selected = list(range(n_total))
    else:
        bad = [n for n in wanted if not 1 <= n <= n_total]
        if bad:
            raise ParameterError(f"selected_trials: trial(s) {bad} do not exist; there are {n_total} usable trials")
        selected = sorted({n - 1 for n in wanted})
    sub = matrix[selected] if selected else matrix[:0]
    mean, sem = compute_group_stats(sub)
    per_auc = compute_auc_matrix(axis, matrix)["per_trial"]
    per_peri = compute_peri_event_matrix(axis, matrix, post, bin_s)["per_trial"]
    g_auc = compute_auc_from_trace(axis, mean) if selected else {"total_auc": 0.0, "positive_auc": 0.0, "negative_auc": 0.0}
    g_peri = compute_peri_event_from_trace(axis, mean, post, bin_s) if selected else {"peak_amplitude": 0.0, "latency": 0.0, "mean_bins": []}
    checked = set(selected)
    GROUP = "GROUP (checked only)"

    trials = [[i + 1, float(trial_times[i]), float(t), float(v)] for i in selected for t, v in zip(axis, matrix[i])]
    auc_rows = [[i + 1, float(t), a["total_auc"], a["positive_auc"], a["negative_auc"], i in checked]
                for i, (t, a) in enumerate(zip(trial_times, per_auc))]
    auc_rows.append([GROUP, None, g_auc["total_auc"], g_auc["positive_auc"], g_auc["negative_auc"], None])
    peak_rows = [[i + 1, float(t), q["peak_amplitude"], q["latency"], i in checked] for i, (t, q) in enumerate(zip(trial_times, per_peri))]
    peak_rows.append([GROUP, None, g_peri["peak_amplitude"], g_peri["latency"], None])
    edges = per_peri[0]["mean_bins"]
    bin_cols = [f"Bin {r}s Mean" for r in bin_ranges(edges)]
    bin_rows = [[i + 1, float(t)] + [b["mean"] for b in q["mean_bins"]] + [i in checked] for i, (t, q) in enumerate(zip(trial_times, per_peri))]
    g_bins = [b["mean"] for b in g_peri["mean_bins"]]
    bin_rows.append([GROUP, None] + g_bins + [None] * (len(edges) - len(g_bins)) + [None])

    tables = {
        "zscore": _frame(["time_from_event_s", "z_score"], list(zip(map(float, axis), map(float, mean)))),
        "mean_sem": _frame(["time_from_event_s", "mean", "sem"], list(zip(map(float, axis), map(float, mean), map(float, sem)))),
        "trials": _frame(["Trial", "Trial Event Time (s)", "time_from_event_s", "z_score"], trials),
        "auc": _frame(["Trial", "Trial Event Time (s)", "Total AUC", "Positive AUC", "Negative AUC", "Checked"], auc_rows),
        "peak": _frame(["Trial", "Trial Event Time (s)", "Peak Amplitude", "Time-to-Peak (s)", "Checked"], peak_rows),
        "bins": _frame(["Trial", "Trial Event Time (s)"] + bin_cols + ["Checked"], bin_rows),
    }
    summary = {"n_trials": n_total, "n_selected": len(selected), "n_events": len(times),
               "group_peak": g_peri["peak_amplitude"], "group_latency_s": g_peri["latency"], "group_auc": g_auc["total_auc"]}
    notes = [f"{len(times) - n_total} of {len(times)} occurrences were too close to the recording's edges and were skipped"] \
        if n_total < len(times) else []
    if time_tests.on:
        _event_time_tests(ctx, cache, axis, sub, pre, time_tests, time_alpha, tables, summary, notes)
    return tables, summary, notes


def _time_settings(p):
    """(TimeTests, alpha) of the time-resolved tests an analysis's parameters ask for."""
    settings = TimeTests(cluster=bool(p["time_cluster"]), bootstrap=bool(p["time_bootstrap"]), cluster_p=p["time_cluster_p"],
                         permutations=p["time_permutations"], resamples=p["time_resamples"], consecutive_s=p["time_consecutive_s"], seed=p["time_seed"])
    if settings.on:
        wrong = settings.problems()
        if not 0 < p["time_alpha"] < 1:
            wrong.append("time_alpha must be between 0 and 1.")
        if wrong:
            raise ParameterError(" ".join(wrong))
    return settings, p["time_alpha"]


def _event_time_tests(ctx, cache, axis, trials, pre, settings, alpha, tables, summary, notes):
    """Event PETH's time-resolved tests (event_time_tests): adds the tables time_tests, time_clusters and time_band, what was found, and the sentence for a
    methods section (summary["time_methods"])."""
    done = event_time_tests(axis, trials, pre, settings, alpha, zscore_options(cache))
    tables.update(done["tables"])
    summary.update(done["summary"])
    notes.extend(done["notes"])
    if done["consecutive_s"] is not None:
        ctx.resolved["time_consecutive_s"] = done["consecutive_s"]


def _single_occurrences(single_times):
    """[(name, [time])] for every occurrence asked for, named "<event> @ <time> s" (with a third decimal where two of an event would share a name)."""
    out = []
    for event, times in single_times.items():
        times = sorted(float(t) for t in times)
        decimals = 2 if len({f"{t:.2f}" for t in times}) == len(times) else 3
        out += [(f"{event} @ {t:.{decimals}f} s", [t]) for t in times]
    return out


@analysis("event_compare", "overlay the average Z-score of several events (or single occurrences): each one's trace, peak, latency, AUC and time bins side by side",
          [Param("events", "strs", None, doc="the events' names as listed (default: every event in the recording)"),
           Param("event_groups", "groups", None, doc="use these {event name: times} instead of looking the events up (what a record stores)"),
           Param("single_times", "groups", None, doc="compare single occurrences instead of averages: {event name: [event times]}, each occurrence its own "
                                                     "series (`events` and `event_groups` are then not used)"),
           _PRE, _POST,
           Param("bin_s", "float", 1.0, doc="width of the post-event mean-time bins")])
def _event_compare(ctx, p):
    """Each event as event_peth does it (every occurrence z-scored against its own baseline, all usable trials averaged), so an event's
    numbers here are its `GROUP` row there with every trial checked; the events are only put side by side. With `single_times` each series is one
    occurrence on its own (that trial's own trace, peak, latency and AUC), named "<event> @ <time> s"."""
    cache = ctx.cache
    pre, post, bin_s = p["pre_s"], p["post_s"], max(0.01, p["bin_s"])
    if pre <= 0 or post <= 0:
        raise ParameterError("pre_s and post_s must be positive")
    if p["single_times"] is not None:
        series = _single_occurrences(p["single_times"])
        if not series:
            raise ParameterError("single_times: there are no occurrences to compare")
        ctx.resolved["single_times"] = {n: sorted(float(t) for t in v) for n, v in p["single_times"].items()}
    else:
        groups = p["event_groups"] if p["event_groups"] is not None else group_markers_by_name(cache, ctx.store_labels)
        names = list(dict.fromkeys(p["events"])) if p["events"] is not None else sorted(groups)
        if not names:
            raise ParameterError("events: there are no events to compare")
        unknown = [n for n in names if n not in groups]
        if unknown:
            shown = ", ".join(sorted(groups)[:20]) + (" ..." if len(groups) > 20 else "")
            raise ParameterError(f"events: no event named {unknown[0]!r} in this recording; it has: {shown or 'none'}")
        ctx.resolved["events"] = names
        ctx.resolved["event_groups"] = {n: [float(t) for t in groups[n]] for n in names}
        series = [(n, sorted(float(t) for t in groups[n])) for n in names]
    _, _, y = normalized_signal(cache)
    clean = smooth_for(cache, y)
    plan = Plan(ctx.progress, [(n, 1) for n, _ in series])
    trace_rows, summary_rows, notes, edges = [], [], [], None
    for name, times in series:
        res = compute_event_zscore_peth(cache["x"], clean, times, pre, post, progress=plan.sub(name), options=zscore_options(cache))
        matrix, axis = res["trial_matrix"], res["time_axis"]
        n = matrix.shape[0]
        if n == 0:
            notes.append(f"{name}: no usable trial (all {len(times)} occurrence(s) too close to the start/end of the recording for this window), left out")
            continue
        if n < len(times):
            notes.append(f"{name}: {len(times) - n} of {len(times)} occurrences were too close to the recording's edges and were skipped")
        mean, sem = compute_group_stats(matrix)
        auc = compute_auc_from_trace(axis, mean)
        peri = compute_peri_event_from_trace(axis, mean, post, bin_s)
        edges = edges or peri["mean_bins"]
        trace_rows += [[name, float(t), float(m), float(s), n] for t, m, s in zip(axis, mean, sem)]
        summary_rows.append([name, len(times), n, peri["peak_amplitude"], peri["latency"], auc["total_auc"], auc["positive_auc"], auc["negative_auc"]]
                            + [b["mean"] for b in peri["mean_bins"]])
    if not summary_rows:
        raise AnalysisError("No usable trials for any of these events — all their occurrences were too close to the start/end of the recording "
                            "for the current window.")
    bin_cols = [f"Bin {r}s Mean" for r in bin_ranges(edges)]
    tables = {
        "traces": _frame(["Event", "time_from_event_s", "mean", "sem", "n"], trace_rows),
        "summary": _frame(["Event", "Occurrences", "Trials", "Peak Amplitude", "Time-to-Peak (s)", "Total AUC", "Positive AUC", "Negative AUC"] + bin_cols,
                          summary_rows),
    }
    return tables, {"n_events": len(summary_rows), "n_trials": sum(r[2] for r in summary_rows)}, notes


@analysis("peak_finder", "statistically significant peaks: across the whole recording, or near events",
          [Param("scope", "choice", "whole", choices=("whole", "one_event", "all_same_name", "scan_all"),
                 doc="whole: peaks anywhere; one_event / all_same_name: is there a peak near the event(s); scan_all: every event type"),
           Param("z_threshold", "float", 5.0, doc="minimum z-score for a peak to count"),
           Param("min_distance_s", "float", 1.0, doc="minimum spacing between peaks (scope whole)"),
           Param("include_troughs", "bool", False, doc="also consider negative dips"),
           Param("event", "str", None, doc="the event's name (scope all_same_name)"),
           Param("event_time", "float", None, doc="the event's time (scope one_event)"),
           Param("event_times", "floats", None, doc="use these event times instead of looking the event up"),
           Param("event_groups", "groups", None, doc="scope scan_all: {event name: times} to scan instead of the recording's own "
                                                      "(what a record stores)"),
           _PRE, _POST,
           Param("start_buffer_s", "float", DEFAULT_START_BUFFER_S, legacy=0.0,
                 doc="seconds at the start of the recording in which no peak is reported (scope whole)"),
           Param("n_shuffles", "int", DEFAULT_SHUFFLES, legacy=0,
                 doc="scopes near events: shifted copies of the event train that measure how often a peak turns up by chance "
                     "and give each event a p-value (0: none)"),
           Param("seed", "int", 0, doc="the shuffles' random seed: the same seed gives the same p-values")])
def _peak_finder(ctx, p):
    cache = ctx.cache
    _, _, y = normalized_signal(cache)
    clean = smooth_for(cache, y)
    x, scope, thr, tr = cache["x"], p["scope"], p["z_threshold"], p["include_troughs"]
    shuffles, seed = p["n_shuffles"], p["seed"]
    if p["start_buffer_s"] < 0:
        raise ParameterError(f"peak_finder: start_buffer_s cannot be negative (got {p['start_buffer_s']!r})")
    if shuffles < 0:
        raise ParameterError(f"peak_finder: n_shuffles cannot be negative (got {shuffles!r})")
    ALIGN = ["Event Time (s)", "Found", "Latency (s)", "Z-score"] + (["p (shuffle)"] if shuffles else [])
    notes = []

    def search(times, label, progress_search=None, progress_null=None):
        results = find_peak_near_events(x, clean, times, p["pre_s"], p["post_s"], z_threshold=thr, include_troughs=tr, progress=progress_search,
                                        options=zscore_options(cache))
        null = None
        if shuffles:
            null = shuffle_null_near_events(x, clean, times, p["pre_s"], p["post_s"], z_threshold=thr, include_troughs=tr,
                                            n_shuffles=shuffles, seed=seed, progress=progress_null, options=zscore_options(cache))
            if not null["available"]:
                notes.append(f"{label}: no chance level could be measured, {null['reason']}")
        return results, null

    def align_rows(results, null):
        rows = [[r["event_time"], r["found"], r["latency"] if r["found"] else None, r["z_score"] if r["found"] else None] for r in results]
        if shuffles:
            p_events = null["p_event"] if null["available"] else [None] * len(results)
            rows = [row + [pe] for row, pe in zip(rows, p_events)]
        return rows

    if scope == "whole":
        peaks = find_significant_peaks(x, clean, z_threshold=thr, min_distance_sec=p["min_distance_s"], include_troughs=tr,
                                       start_buffer_s=p["start_buffer_s"])
        if p["start_buffer_s"] > 0 and p["start_buffer_s"] >= x[-1] - x[0]:
            notes.append(f"the start buffer ({p['start_buffer_s']:g} s) covers the whole recording, so nothing was searched")
        return ({"peaks": _frame(["time_s", "z_score", "kind"], [[q["time"], q["z_score"], q["kind"]] for q in peaks])},
                {"n_peaks": len(peaks)}, notes)
    if scope == "one_event":
        if p["event_time"] is None and not p["event_times"]:
            raise ParameterError("peak_finder: scope one_event needs event_time")
        times = p["event_times"] or [p["event_time"]]
    elif scope == "all_same_name":
        if not p["event"] and not p["event_times"]:
            raise ParameterError("peak_finder: scope all_same_name needs event")
        times = _event_times(ctx, p["event"], p["event_times"])
    else:
        times = None
    if times is not None:
        ctx.resolved["event_times"] = [float(t) for t in times]
        plan = Plan(ctx.progress, [("Searching for peaks", 1)] + ([("Shuffling event times", shuffles)] if shuffles else []))
        results, null = search(times, "these events", plan.sub("Searching for peaks"), plan.sub("Shuffling event times") if shuffles else None)
        summary = {"n_events": len(results), "n_found": sum(1 for r in results if r["found"])}
        if null is not None and null["available"]:
            summary.update(chance_hit_rate=null["chance_hit_rate"], expected_found_by_chance=null["expected_by_chance"], p_shuffle=null["p_count"])
        return {"alignment": _frame(ALIGN, align_rows(results, null))}, summary, notes
    groups = p["event_groups"] if p["event_groups"] is not None else group_markers_by_name(cache, ctx.store_labels)
    ctx.resolved["event_groups"] = {name: [float(t) for t in times] for name, times in groups.items()}
    plan = Plan(ctx.progress, [(name, max(1, len(t)) * (1 + shuffles)) for name, t in groups.items()])
    by_event, nulls = {}, {}
    for name, t in groups.items():
        by_event[name], nulls[name] = search(t, name, progress_null=plan.sub(name) if shuffles else None)
    scan_cols = ["Event", "Occurrences", "Found", "Hit Rate", "Avg Z (found only)"]
    held = None
    if shuffles:                                              # p across the event types looked at: Holm, as in the group analysis
        adjusted = holm_adjust([null["p_count"] if null["available"] else None for null in nulls.values()])
        held = {name: dict(null, p_count_holm=p) for (name, null), p in zip(nulls.items(), adjusted)}
        scan_cols += ["Chance Hit Rate", "p (shuffle)", "p (Holm)"]
    scan = [[r["event"], r["occurrences"], r["found"], r["hit_rate"], r["avg_z"]] + ([r["chance_hit_rate"], r["p_shuffle"], r["p_holm"]] if shuffles else [])
            for r in peak_scan_summary(by_event, held)]       # the same rows, in the same order, as the engine's compute.peaks gives PyAT's window
    detail = [[name] + row for name, results in by_event.items() for row in align_rows(results, nulls[name])]
    return ({"scan": _frame(scan_cols, scan), "alignment": _frame(["Event"] + ALIGN, detail)},
            {"n_event_types": len(by_event)}, notes)


@analysis("event_intervals", "the time between markers: since the previous of the same store, and of any",
          [Param("markers", "markers", None, doc="the markers to measure, [{time, store, label, phase}, ...] "
                                                 "(default: the recording's own markers; a record stores what was measured)")])
def _event_intervals(ctx, p):
    markers = p["markers"] if p["markers"] is not None else ctx.cache.get("markers", [])
    if not markers:
        raise AnalysisError("No markers currently on the plot to measure.")
    rows = compute_marker_intervals(markers)
    ctx.resolved["markers"] = [{k: m.get(k) for k in ("time", "store", "label", "phase")} for m in markers]
    table = _frame(["time_s", "store", "label", "phase", "dt_since_prev_same_store_s", "dt_since_prev_any_s"],
                   [[r["time"], r["store"], r["label"], r["phase"], r["dt_store"], r["dt_global"]] for r in rows])
    return {"intervals": table}, {"n_markers": len(rows)}, []


# ---------------------------------------------------------------------------
# Whole-recording outputs
# ---------------------------------------------------------------------------

@analysis("process", "the processed traces themselves: dF/F and the raw per-wavelength channels",
          [Param("signals", "str", None, doc="comma-separated signal keys (default: every one the recording offers)")])
def _process(ctx, p):
    cache = ctx.cache
    signals = cache.get("signals")
    if signals:
        keys = [k.strip() for k in p["signals"].split(",")] if p["signals"] else list(signals)
        missing = [k for k in keys if k not in signals]
        if missing:
            raise ParameterError(f"signals: no signal(s) {missing}; the recording has {list(signals)}")
        cols = {k: as_float64(signals[k]["y"]) for k in keys}
    elif cache.get("source") == "Oxysoft":
        cols = {f"O2Hb {i + 1}": row for i, row in enumerate(cache["o2hb"])}
        cols.update({f"HHb {i + 1}": row for i, row in enumerate(cache["hhb"])})
    elif "y_columns" in cache:
        cols = dict(cache["y_columns"])
    else:
        cols = {"signal": normalized_signal(cache)[2]}
    table = pd.DataFrame({"time_s": as_float64(cache["x"]), **cols})
    return {"trace": table}, {"n_samples": len(table), "columns": list(cols)}, []


def _whole_zscore(y, method):
    """(z, mean, SD): `y` z-scored over the whole recording. "standard" takes the mean and SD of every sample; "robust" the baseline rule the
    other analyses use (samples further than 5 robust SDs from the median are pulled in to that limit first, so a few large transients do not
    shrink every other z-score). A flat trace has no scale: its z-score is 0 (SD 0). Samples that are NaN stay NaN."""
    y = as_float64(y)
    finite = y[np.isfinite(y)]
    if not finite.size:
        return np.full_like(y, np.nan), float("nan"), float("nan")
    mu, sd = _baseline_mean_std(finite) if method == "robust" else (np.mean(finite), np.std(finite))
    mu, sd = float(mu), float(sd)
    if sd == 0 or sd <= 1e-12 * float(np.max(np.abs(finite))):
        return np.zeros_like(y), mu, 0.0
    return (y - mu) / sd, mu, sd


def _extreme_rows(arrays, max_points):
    """The rows to keep so the arrays have about `max_points` rows between them: the rows are cut into stretches, and the lowest and the highest
    sample of every array in every stretch is kept (plus the first and last row), so no peak or dip is lost. Everything if `max_points` is 0 or
    the arrays are no longer than it. A slice or a sorted array of row numbers."""
    n = len(arrays[0])
    if max_points <= 0 or n <= max_points:
        return slice(None)
    stretches = max(1, max_points // (2 * len(arrays)))
    edges = np.linspace(0, n, stretches + 1, dtype=np.int64)
    rows = {0, n - 1}
    for a in arrays:
        a = np.asarray(a, dtype=float)
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi > lo:
                part = a[lo:hi]
                rows.add(int(lo) + int(np.argmin(part)))
                rows.add(int(lo) + int(np.argmax(part)))
    return np.array(sorted(rows), dtype=np.int64)


OVERVIEW_RATIOS = (("Signal", "Control"), ("Signal", "Control Fit"))      # what `recording_overview` divides, when asked for ratios
RATIO_FLOOR = 0.1                    # no ratio where either trace is under this part of its median level: the light is off, and a ratio of two near-zeros says nothing


def _overview_ratios(arrays, x):
    """{"A / B": values} for every pair of OVERVIEW_RATIOS that `arrays` has both of, NaN where either trace is below RATIO_FLOOR of its median
    level (or B is 0), and one note saying how long that was for each (none if it was never)."""
    ratios, blank = {}, []
    for top, bottom in OVERVIEW_RATIOS:
        if top not in arrays or bottom not in arrays:
            continue
        a, b = arrays[top], arrays[bottom]
        lit = (b != 0) & (np.abs(a) >= RATIO_FLOOR * np.median(np.abs(a))) & (np.abs(b) >= RATIO_FLOOR * np.median(np.abs(b)))
        name = f"{top} / {bottom}"
        ratios[name] = np.divide(a, b, out=np.full(len(a), np.nan), where=lit)
        off = int(len(a) - np.count_nonzero(lit))
        if off:
            blank.append(f"{name} for {off * float(x[-1] - x[0]) / max(len(x) - 1, 1):.1f} s")
    notes = [f"Ratios are left empty where a trace is below {RATIO_FLOOR:.0%} of its median level (the light is off): {', '.join(blank)}"] if blank else []
    return ratios, notes


@analysis("recording_overview", "the whole recording's traces one above another (control, signal, control fit, dF/F) with the Z-score of the dF/F over the whole recording",
          [_SIGNAL,
           Param("method", "choice", "standard", choices=("standard", "robust"),
                 doc="standard: (x - mean) / SD of the whole trace; robust: the same with the mean and SD taken after samples further than 5 robust SDs "
                     "from the median are pulled in to that limit (the rule the other analyses use for a baseline), so a few large transients do not shrink every z-score"),
           Param("max_points", "int", 0, doc="0: every sample; otherwise about this many rows in all: the recording is cut into stretches and the lowest and "
                                             "highest sample of every trace in each is kept, so every peak and dip stays (for drawing; the Z-score is taken over every sample)"),
           Param("panels", "strs", None, doc="which panels to keep, in the order to keep them (default: all, in the order of the recording): for a TDT recording "
                                             "Control, Signal, Control Fit, Z-Score, ΔF/F; for any other, each channel and Z-Score (<channel>). The Z-score is "
                                             "taken whichever are kept"),
           Param("ratios", "bool", False, doc="also the columns Signal / Control and Signal / Control Fit (those whose two panels are kept) of a TDT recording, "
                                              "empty where either trace is below a tenth of its median level (the light is off)")])
def _recording_overview(ctx, p):
    """A TDT recording gives Control (the isosbestic stream), Signal (the main driver), Control Fit (the control as fitted to the signal, what motion
    correction subtracts), Z-Score (of `signal`, the dF/F unless asked otherwise) and ΔF/F; any other recording gives each of its channels (what the
    click analyses use) and the Z-Score of each, named "Z-Score (<channel>)". `panels` keeps only some of them, in the order given."""
    cache = ctx.cache
    signals = cache.get("signals")
    method = p["method"]
    cols, scored = {}, {}
    if signals:
        key = p["signal"]
        if key not in signals:
            raise ParameterError(f"signal: no signal {key!r}; the recording has {', '.join(signals)}")
        iso, driver, dff = signals.get("isosbestic"), signals.get("main_driver"), signals.get("normalized")
        if iso is not None:
            cols["Control"] = iso["y"]
        if driver is not None:
            cols["Signal"] = driver["y"]
        if iso is not None and driver is not None and "raw" in cache and len(cache["raw"]) == len(driver["y"]):
            cols["Control Fit"] = as_float64(driver["y"]) - as_float64(cache["raw"])
        scored["Z-Score"] = signals[key]["y"]
        if dff is not None:
            cols["ΔF/F"] = dff["y"]
    else:
        channels = list(cache["y_columns"].items()) if cache.get("y_columns") else signal_channels(cache)
        for label, y in channels:
            cols[str(label)] = y
            scored[f"Z-Score ({label})"] = y
    zscores, stats = {}, []
    for name, y in scored.items():
        z, mu, sd = _whole_zscore(y, method)
        zscores[name] = z
        stats.append((name, mu, sd))
    if signals:                                                       # Z-Score sits between the fit and the dF/F, as the panels read
        ordered = {k: v for k, v in cols.items() if k != "ΔF/F"}
        ordered.update(zscores)
        if "ΔF/F" in cols:
            ordered["ΔF/F"] = cols["ΔF/F"]
    else:
        ordered = {**cols, **zscores}
    available = list(ordered)
    if p["panels"] is not None:                                       # only these, in this order (a name twice is once)
        names = list(dict.fromkeys(p["panels"]))
        if not names:
            raise ParameterError(f"panels: name at least one panel; the recording has {', '.join(available)}")
        unknown = [n for n in names if n not in ordered]
        if unknown:
            raise ParameterError(f"panels: no panel {unknown[0]!r}; the recording has {', '.join(available)}")
        ordered = {n: ordered[n] for n in names}
    x = as_float64(cache["x"])
    arrays = {k: as_float64(v) for k, v in ordered.items()}
    ratios, ratio_notes = _overview_ratios(arrays, x) if p["ratios"] and signals else ({}, [])
    thinned = list(arrays.values())
    for r in ratios.values():                                         # (its lowest and highest of each stretch, and a row where it is empty)
        thinned += [np.where(np.isnan(r), np.inf, r), np.where(np.isnan(r), -np.inf, r)]
    keep = _extreme_rows(thinned, p["max_points"])
    table = pd.DataFrame({"time_s": x[keep], **{k: v[keep] for k, v in arrays.items()}, **{k: v[keep] for k, v in ratios.items()}})
    notes = [f"{name}: the trace is flat, so its Z-score is 0" for name, _mu, sd in stats if sd == 0] + ratio_notes
    name0, mu0, sd0 = stats[0]
    summary = {"n_samples": int(len(x)), "n_rows": int(len(table)), "duration_s": float(x[-1] - x[0]) if len(x) else 0.0,
               "zscore_mean": mu0, "zscore_sd": sd0, "panels": list(ordered), "available_panels": available}
    if ratios:                                                        # (over every sample that has a value, not the rows kept)
        summary["ratio_medians"] = {name: float(np.nanmedian(r)) for name, r in ratios.items() if np.isfinite(r).any()}
    return {"overview": table}, summary, notes


def run_group_from_spec(spec, out_dir=None, progress=None):
    """The group analysis for a GroupSpec or its dict (what analysis_settings.json holds), as an AnalysisResult
    whose tables are the group's result tables. Writes the tables, report to `out_dir` if given."""
    spec = spec if isinstance(spec, GroupSpec) else GroupSpec.from_dict(spec)
    problems = spec.problems()
    if problems:
        raise ParameterError("The group settings are not usable: " + " ".join(problems))
    if is_designed(spec.subjects):                                  # (number the sessions here, so that what is returned says which was which)
        spec = replace(spec, subjects=assign_sessions(spec.subjects))
    results = run_group_analysis(spec, out_dir=out_dir, progress=progress)
    tables = {k: v for k, v in results.frames().items() if len(v)}
    traces = trace_frame(results) if isinstance(getattr(results, "traces", None), dict) else None
    if traces is not None and len(traces):
        tables["mean_traces"] = traces                           # what mean_traces.csv holds; PyAT draws it
    notes = [n["text"] for n in results.notes]
    result = AnalysisResult("group_analysis", spec.to_dict(), tables, {"files": results.files}, notes)
    return result, results


GROUP_KIND = "group_analysis"     # the kind a provenance record of a group analysis carries
VIEW_KIND = "view"                # the kind a provenance record of an Export View carries
VIEW_PARAMETERS = ("x_range", "y_range", "signals", "show_grid", "attributes", "traces")


def run_view(cache, parameters=None, *, store_labels=None):
    """The numbers of an Export View, as an AnalysisResult: `tables["data"]` is the CSV beside the figure — every sample in view, the
    time and a column per trace — and `tables["markers"]` the markers in view (when there are any). `parameters` are a view's
    (viewplan.ViewPlan.parameters(): "x_range", "y_range", "signals", "show_grid", "attributes"); none shows all of the recording.
    "attributes" is whatever the viewer drew the view with (a title, labels, colours): kept as it is, it changes no number.
    This is what `reproduce` runs for a "view" record: nothing is drawn."""
    from . import viewplan

    p = dict(parameters or {})
    unknown = sorted(set(p) - set(VIEW_PARAMETERS))
    if unknown:
        raise ParameterError(f"a view has no parameter {', '.join(map(repr, unknown))}; its parameters are: {', '.join(VIEW_PARAMETERS)}")
    view = viewplan.plan_view(cache, signals=p.get("signals"), xlim=p.get("x_range"), ylim=p.get("y_range"), show_grid=p.get("show_grid", True),
                              store_labels=store_labels, attributes=p.get("attributes"))
    tables = {"data": view.data_table()}
    if view.markers:
        tables["markers"] = view.markers_table()
    return AnalysisResult(VIEW_KIND, view.parameters(), tables, {"samples": len(tables["data"]), "traces": [t.csv_name for t in view.traces]}, [])
