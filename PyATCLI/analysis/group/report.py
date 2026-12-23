"""
analysis/group/report.py
------------------------
A group analysis written down: every table as a CSV file, and a plain-text report (design, results per
measure, notes, and a methods paragraph to adapt). Files are UTF-8 with a byte-order mark so Excel reads the
superscript 1 / 0 in marker names correctly.
"""

import json
import math
import os

import numpy as np
import pandas as pd

from ...methods import processing_text
from ..timewise import bootstrap_method_text, cluster_method_text
from . import CORRECTION_LABELS, METRIC_LABELS
from .compare import ALL, ALL_ANIMALS, EXACT_LIMIT
from .design import assign_sessions, cell_label, factor_levels, factor_names, is_designed, recording_labels, write_design
from .overlays import animal_matrix, recording_matrix
from .timetests import BASELINE, BOOTSTRAP, CLUSTER, LEVEL, consecutive_of, settings_of

REPORT_FILENAME = "analysis_report.txt"
NOTES_FILENAME = "analysis_notes.json"          # what the analysis said (notes) and ran on (software): no table holds them, a folder read back needs them
DESIGN_FILENAME = "design.csv"                  # a group with a design: the recordings, their subjects, factors and sessions (`group setup --design` reads it)

_SIGNAL_TEXT = {"dff": "dF/F minus the baseline mean", "zscore": "z-score against the baseline"}
_REGION_SIGNAL_TEXT = {"dff": "dF/F minus the mean of the recording's baseline region", "zscore": "z-score against the recording's baseline region"}
_DIRECTION_TEXT = {"positive": "the largest positive value", "negative": "the largest negative value",
                   "absolute": "the largest deflection in either direction (signed)"}

CSV_NAMES = {
    "trials": "trials_long.csv",
    "subject_means": "subject_means.csv",
    "session_means": "session_means.csv",
    "descriptives": "descriptives.csv",
    "models": "models.csv",
    "fixed_effects": "model_fixed_effects.csv",
    "omnibus": "model_omnibus_tests.csv",
    "variance": "model_variance_components.csv",
    "estimated_means": "estimated_means.csv",
    "pairwise": "posthoc_pairwise_comparisons.csv",
    "diagnostics": "model_residuals.csv",
    "random_effects": "model_random_effects.csv",
    "comparisons_within": "comparisons_within_animals.csv",
    "comparisons_across": "comparisons_across_animals.csv",
    "anova": "repeated_measures_anova.csv",
    "session_trends": "session_trends.csv",
    "session_pairs": "session_pairs.csv",
    "session_traces": "session_traces.csv",
    "comparison_traces": "comparison_traces.csv",
    "time_tests": "time_tests.csv",
    "time_clusters": "time_clusters.csv",
    "time_bands": "time_bands.csv",
}

# The mean traces as matrices too, to take into other programs: a row per animal (or per recording of a design) and marker, a column per time point.
# They are not read back: mean_traces.csv and session_traces.csv hold the same numbers.
ANIMAL_MATRIX_FILENAME = "matrix_animals_by_time.csv"
RECORDING_MATRIX_FILENAME = "matrix_recordings_by_time.csv"

# (session_means, session_traces and the session tables are made by a design with sessions only; the comparisons, their traces and the ANOVA by one that
# compares a factor; the time tables by a group that asks for time-resolved tests.)
# Where each table of a group analysis goes in its folder (the CSVs above, and the mean traces), and the columns of each that are ALWAYS there — a
# program that reads a group's folder (PyAT's Open Results) may ask for them by name. A table can have more columns, and more tables can appear;
# removing or renaming a listed table, file or column is a breaking change (engine/contract.py, ops.PROTOCOL_VERSION). Tables with no rows are not written.
TABLE_FILES = {**CSV_NAMES, "mean_traces": "mean_traces.csv"}

GROUP_TABLES = {
    "trials": ["subject", "marker", "trial", "event_time", "valid", "auc", "peak", "mean", "latency", "decay"],
    "subject_means": ["subject", "marker", "measure", "n", "mean"],
    "session_means": ["subject", "session", "marker", "measure", "n", "mean"],
    "descriptives": ["measure", "marker", "n_subjects", "n_trials", "mean_of_subject_means", "sd_of_subject_means", "sem", "ci_low", "ci_high"],
    "models": ["measure", "basis", "status", "formula", "n_observations", "n_subjects", "converged"],
    "fixed_effects": ["measure", "basis", "term", "estimate", "se", "ci_low", "ci_high"],
    "omnibus": ["measure", "basis", "test"],
    "variance": ["measure", "basis", "component", "variance"],
    "estimated_means": ["measure", "basis", "marker", "mean", "se", "ci_low", "ci_high"],
    "pairwise": ["measure", "basis", "marker_a", "marker_b", "difference", "se", "p_adjusted", "significant"],
    "diagnostics": ["subject", "marker", "measure", "observed", "fitted", "resid"],
    "random_effects": ["measure", "basis", "subject", "effect"],
    "mean_traces": ["marker", "subject", "n_trials", "time", "value"],
    "comparisons_within": ["factor", "stratum", "subject", "marker", "measure", "level_a", "level_b", "n_a", "n_b", "mean_a", "mean_b", "difference",
                           "p", "p_adjusted", "significant", "p_smallest"],
    "comparisons_across": ["factor", "stratum", "marker", "measure", "level_a", "level_b", "n_subjects", "mean_a", "mean_b", "difference", "p_t",
                           "p_permutation", "p_smallest", "p_model"],
    "anova": ["factor", "stratum", "measure", "effect", "n_subjects", "df_effect", "df_error", "F", "p", "p_gg"],
    "session_trends": ["subject", "marker", "measure", "n", "slope", "p", "test"],
    "session_pairs": ["marker", "measure", "session_a", "session_b", "n_subjects", "difference", "p", "p_adjusted", "significant"],
    "session_traces": ["subject", "session", "marker", "n_trials", "time", "value"],
    "comparison_traces": ["factor", "stratum", "subject", "marker", "level", "n", "time", "value", "sem"],
    "time_tests": ["against", "stratum", "subject", "marker", "level_a", "level_b", "procedure", "unit_kind", "n_a", "n_b", "p_smallest", "n_periods",
                   "periods"],
    "time_clusters": ["against", "stratum", "subject", "marker", "level_a", "level_b", "unit_kind", "start_s", "end_s", "sign", "mass", "p", "significant"],
    "time_bands": ["subject", "marker", "unit_kind", "n", "time", "mean", "lower", "upper", "excludes_zero", "sustained"],
}


def measure_units(measure, signal):
    """Units of a measure, as text: the trace's own unit for amplitudes, its unit x seconds for the AUC."""
    trace = "dF/F" if signal == "dff" else "z"
    return {"auc": f"{trace} x s", "peak": trace, "mean": trace, "latency": "s", "decay": "s"}[measure]


def trace_frame(results):
    """The mean traces in long format: marker, subject, n_trials, time, value; with factors in the design, "cell" and a column per factor before them."""
    if results.cells:
        factors = factor_names(results.spec.subjects)
        pieces = []
        for label, cell in results.cells.items():
            table = trace_frame(cell)
            if not len(table):
                continue
            levels = cell.spec.subjects[0]["factors"]
            for position, (column, value) in enumerate([("cell", label)] + [(f, levels[f]) for f in factors]):
                table.insert(position, column, value)
            pieces.append(table)
        return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=["cell", *factors, "marker", "subject", "n_trials", "time", "value"])
    grid = results.trace_grid
    rows = []
    for subject, by_marker in results.traces.items():
        for marker, tr in by_marker.items():
            if tr["n"] == 0:
                continue
            rows.append(pd.DataFrame({"marker": marker, "subject": subject, "n_trials": tr["n"],
                                      "time": grid, "value": tr["mean"]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["marker", "subject", "n_trials", "time", "value"])


def write_group_results(results, directory):
    """Write every table as CSV and the text report into `directory` (created if needed). Returns the paths."""
    os.makedirs(directory, exist_ok=True)
    paths = []
    frames = results.frames()
    for name, filename in CSV_NAMES.items():
        df = frames.get(name)
        if df is None or not len(df):
            continue
        path = os.path.join(directory, filename)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    traces = trace_frame(results)
    if len(traces):
        path = os.path.join(directory, "mean_traces.csv")
        traces.to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    for filename, matrix in ((ANIMAL_MATRIX_FILENAME, animal_matrix(results)), (RECORDING_MATRIX_FILENAME, recording_matrix(results))):
        if len(matrix):
            path = os.path.join(directory, filename)
            matrix.to_csv(path, index=False, encoding="utf-8-sig")
            paths.append(path)
    path = os.path.join(directory, REPORT_FILENAME)
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(report_text(results))
    paths.append(path)
    path = os.path.join(directory, NOTES_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"notes": [dict(n) for n in results.notes], "software": dict(results.software)}, f, indent=2, ensure_ascii=False)
    paths.append(path)
    if is_designed(results.spec.subjects):
        paths.append(write_design(os.path.join(directory, DESIGN_FILENAME), results.spec.subjects))
    return paths


def read_group_notes(directory):
    """(notes, software) a group's folder holds — what the analysis said and ran on, as write_group_results saved them; ([], {}) for a folder
    from before they were saved or one that cannot be read."""
    try:
        with open(os.path.join(directory, NOTES_FILENAME), "r", encoding="utf-8") as f:
            doc = json.load(f)
        return [dict(n) for n in doc.get("notes") or []], dict(doc.get("software") or {})
    except (OSError, ValueError, TypeError):
        return [], {}


def _num(v, digits=4):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return f"{v:.{digits}g}"


def _p(v):
    if v is None or not np.isfinite(v):
        return "-"
    return "<0.0001" if v < 1e-4 else f"{v:.4f}"


def _peq(v):
    """'p = 0.0123' or 'p < 0.0001'."""
    text = _p(v)
    return f"p {text}" if text.startswith("<") else f"p = {text}"


def _table(df, columns, headers, indent=6):
    if not len(df):
        return " " * indent + "(none)\n"
    shown = pd.DataFrame({h: df[c] for c, h in zip(columns, headers)})
    return "\n".join(" " * indent + line for line in shown.to_string(index=False, justify="left").splitlines()) + "\n"


def _subjects(spec):
    """The subjects (animals) of a group, each once, in the order they are listed."""
    return list(dict.fromkeys(s["subject"] for s in spec.subjects))


def report_text(results):
    """The plain-text report."""
    spec = results.spec
    out = []
    add = out.append
    subjects = _subjects(spec)
    add(f"GROUP ANALYSIS: {spec.group_name}")
    add("=" * (16 + len(spec.group_name)))
    add(f"Subjects ({len(subjects)}): " + ", ".join(subjects))
    if is_designed(spec.subjects):
        _design_lines(add, spec)
    add(f"Markers ({len(spec.markers)}): " + ", ".join(spec.markers))
    baseline = "one region of each recording" if spec.region_baseline else f"{spec.baseline[0]:g} to {spec.baseline[1]:g} s"
    add(f"Window: {spec.pre:g} s before to {spec.post:g} s after each event; baseline {baseline}; response {spec.response[0]:g} to {spec.response[1]:g} s")
    if spec.region_baseline:
        add("Baseline regions (seconds of each recording as recorded):")
        for label, entry in zip(recording_labels(spec.subjects), spec.subjects):
            region = entry.get("region")
            add(f"  {label}: " + (f"{region[0]:g} to {region[1]:g} s" if region is not None else "none recorded"))
    signal_text = (_REGION_SIGNAL_TEXT if spec.region_baseline else _SIGNAL_TEXT).get(spec.signal, spec.signal)
    add(f"Signal: {signal_text}"
        + (f"; smoothed with a {spec.smooth_seconds:g} s moving average" if spec.smooth_seconds > 0 else "; not smoothed")
        + f"; motion correction {spec.regression_method.upper()}")
    add("Measures: " + ", ".join(f"{METRIC_LABELS[m]} ({measure_units(m, spec.signal)})" for m in spec.metrics)
        + f"; peak = {_DIRECTION_TEXT[spec.peak_direction]}; decay = time to fall to {spec.decay_fraction:.0%} of the peak")
    add("")

    if results.cells:
        for number, (label, cell) in enumerate(results.cells.items(), start=1):
            title = f"CELL {number} OF {len(results.cells)}: {label}"
            add("#" * len(title))
            add(title)
            add("#" * len(title))
            names = _subjects(cell.spec)
            add(f"Subjects ({len(names)}): " + ", ".join(names) + f"; recordings: {len(cell.spec.subjects)}")
            add("")
            _results_lines(add, cell)
            _note_lines(add, [n for n in cell.notes if not n.get("loading")], f"NOTES ON {label}")
        _comparison_lines(add, results)
        _time_level_lines(add, results)
        _session_lines(add, results)
        _note_lines(add, [n for n in results.notes if "cell" not in n or n.get("loading")], "NOTES")
    else:
        _results_lines(add, results)
        _session_lines(add, results)
        _note_lines(add, results.notes, "NOTES")
    add("METHODS (a starting point to adapt)")
    add(_methods(results))
    return "\n".join(out) + "\n"


def _design_lines(add, spec):
    """The design in the head of the report: the factors and their levels, and how many sessions each subject has (in each cell)."""
    factors = factor_names(spec.subjects)
    subjects = _subjects(spec)
    add(f"Recordings: {len(spec.subjects)}")
    if not factors:
        counts = {name: sum(1 for s in spec.subjects if s["subject"] == name) for name in subjects}
        add("  Sessions per subject: " + ", ".join(f"{name} {n}" for name, n in counts.items()))
        return
    add("Factors: " + "; ".join(f"{name} ({', '.join(str(v) for v in levels)})" for name, levels in factor_levels(spec.subjects).items()))
    rows = [{"cell": cell_label(s, factors), "subject": s["subject"]} for s in spec.subjects]
    table = pd.DataFrame(rows).groupby(["cell", "subject"], sort=False).size().unstack(fill_value=0)
    table = table.reindex(index=list(dict.fromkeys(r["cell"] for r in rows)), columns=subjects, fill_value=0)
    table.index.name = None
    table.columns.name = None
    add("  Sessions in each cell, by subject:")
    add("\n".join("    " + line for line in table.to_string().splitlines()))


def _have(table):
    return table is not None and len(table) > 0


def _banner(add, title):
    add("#" * len(title))
    add(title)
    add("#" * len(title))


def _columns(df, pairs, indent=4):
    """A table of the report from [(heading, [text per row]), ...]; a heading given None is left out."""
    shown = pd.DataFrame({heading: values for heading, values in pairs if values is not None})
    return "\n".join(" " * indent + line for line in shown.to_string(index=False, justify="left").splitlines())


def _where(df):
    """The stratum column of a comparison table, or None where there is only the one."""
    values = [str(v) for v in df["stratum"]]
    return None if all(v == ALL for v in values) else values


def _comparison_lines(add, results):
    """The levels of the compared factor: within each animal, then across animals with the repeated-measures ANOVA."""
    spec = results.spec
    within, across, anova = results.comparisons_within, results.comparisons_across, results.anova
    if not spec.compare or not (_have(within) or _have(across)):
        return
    correction = CORRECTION_LABELS.get(spec.correction, spec.correction)
    levels = factor_levels(spec.subjects)[spec.compare]
    _banner(add, f"COMPARISONS: {spec.compare} ({' / '.join(str(v) for v in levels)})")
    add("Every recording is one session, worth the mean of its trials. Measures are not corrected for each other.")
    add("")
    if _have(within):
        add("WITHIN EACH ANIMAL: its sessions are the observations (two-sided permutation test on the difference of the means)")
        add(f"p adjusted by {correction} within an animal and measure, over markers and pairs of levels (significant at {spec.alpha:g}: marked *).")
        for measure in spec.metrics:
            d = within[within["measure"] == measure]
            if not len(d):
                continue
            add("")
            add(f"  {METRIC_LABELS[measure]} ({measure_units(measure, spec.signal)})")
            add(_columns(d, [("where", _where(d)), ("animal", [str(v) for v in d["subject"]]), ("marker", [str(v) for v in d["marker"]]),
                             ("comparison", [f"{a} - {b}" for a, b in zip(d["level_a"], d["level_b"])]),
                             ("sessions", [f"{int(a)} / {int(b)}" for a, b in zip(d["n_a"], d["n_b"])]),
                             ("means", [f"{_num(a)} / {_num(b)}" for a, b in zip(d["mean_a"], d["mean_b"])]),
                             ("difference", [_num(v) for v in d["difference"]]), ("Hedges g", [_num(v, 3) for v in d["hedges_g"]]),
                             ("p", [_p(v) for v in d["p"]]), ("p adjusted", [_p(v) for v in d["p_adjusted"]]),
                             ("smallest possible p", [_p(v) for v in d["p_smallest"]]), ("", ["*" if v else "" for v in d["significant"]])]))
        add("")
    if _have(across):
        add("ACROSS ANIMALS: animals are the observations, each worth the mean of its sessions in a level")
        add(f"Paired t-test, exact sign-flip permutation test and the trial-level mixed model; p adjusted by {correction} within a measure, over markers and pairs.")
        for measure in spec.metrics:
            d = across[across["measure"] == measure]
            if not len(d):
                continue
            add("")
            add(f"  {METRIC_LABELS[measure]} ({measure_units(measure, spec.signal)})")
            names = [("where", _where(d)), ("marker", [str(v) for v in d["marker"]]), ("comparison", [f"{a} - {b}" for a, b in zip(d["level_a"], d["level_b"])])]
            add(_columns(d, names + [("animals", [str(int(v)) for v in d["n_subjects"]]),
                                     ("means", [f"{_num(a)} / {_num(b)}" for a, b in zip(d["mean_a"], d["mean_b"])]),
                                     ("difference", [_num(v) for v in d["difference"]]),
                                     ("95% CI", [f"[{_num(a)}, {_num(b)}]" for a, b in zip(d["ci_low"], d["ci_high"])]),
                                     ("dz", [_num(v, 3) for v in d["dz"]])]))
            add(_columns(d, names + [("t(df)", [f"t({_num(df)}) = {_num(t)}" for df, t in zip(d["df"], d["t"])]),
                                     ("p t", [_p(v) for v in d["p_t"]]), ("adjusted", [_p(v) for v in d["p_t_adjusted"]]),
                                     ("p permutation", [_p(v) for v in d["p_permutation"]]), ("adjusted ", [_p(v) for v in d["p_permutation_adjusted"]]),
                                     ("smallest possible", [_p(v) for v in d["p_smallest"]]),
                                     ("p mixed model", [_p(v) for v in d["p_model"]]), ("adjusted  ", [_p(v) for v in d["p_model_adjusted"]])]))
            e = anova[anova["measure"] == measure] if _have(anova) else []
            if len(e):
                add("    Repeated-measures ANOVA on each animal's means:")
                for _index, r in e.iterrows():
                    where = "" if str(r["stratum"]) == ALL else f"{r['stratum']}: "
                    line = (f"      {where}{r['effect']}: F({int(r['df_effect'])}, {int(r['df_error'])}) = {_num(r['F'])}, {_peq(r['p'])}")
                    if int(r["df_effect"]) > 1:
                        line += f"  (Greenhouse-Geisser epsilon {_num(r['epsilon_gg'], 3)}: {_peq(r['p_gg'])})"
                    add(line + f"; partial eta squared {_num(r['partial_eta_sq'], 3)}; {int(r['n_subjects'])} animals")
        add("")


def _session_lines(add, results):
    """The trend of the session means over the session numbers (the pairs of sessions are in their table)."""
    spec = results.spec
    trends = results.session_trends
    if not _have(trends):
        if _have(results.session_pairs):
            add(f"SESSIONS: pairs of sessions across animals are in {CSV_NAMES['session_pairs']}.")
            add("")
        return
    _banner(add, "SESSIONS: the slope of the session means on the session number")
    add("Within an animal: a permutation test over the orders its sessions could have come in. Across animals: a t-test on their slopes.")
    if _have(results.session_pairs):
        add(f"One session against another, across animals: {CSV_NAMES['session_pairs']}.")
    for measure in spec.metrics:
        d = trends[trends["measure"] == measure]
        if not len(d):
            continue
        add("")
        add(f"  {METRIC_LABELS[measure]} ({measure_units(measure, spec.signal)} per session)")
        add(_columns(d, [("cell", [str(v) for v in d["cell"]] if "cell" in d.columns else None), ("animal", [str(v) for v in d["subject"]]),
                         ("marker", [str(v) for v in d["marker"]]),
                         ("n", [f"{int(n)} {'animals' if str(s) == ALL_ANIMALS else 'sessions'}" for n, s in zip(d["n"], d["subject"])]),
                         ("slope", [_num(v) for v in d["slope"]]), ("p", [_p(v) for v in d["p"]]),
                         ("smallest possible p", [_p(v) for v in d["p_smallest"]])]))
    add("")


def _text(v):
    """A cell of a table that may be empty ("" in memory, NaN once read back from its CSV)."""
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def _time_rows(results, against):
    tests = results.time_tests
    return tests[tests["against"] == against] if _have(tests) else []


def _time_tables(add, spec, rows, names):
    """One table of the report per method, the columns that say which test it is made by `names(rows of that method)`."""
    for method, title in ((CLUSTER, f"Cluster-based permutation (periods: clusters with p < {spec.alpha:g})"),
                          (BOOTSTRAP, f"Bootstrap interval of the mean ({100 * (1 - spec.alpha):g}%; periods: off zero for at least {consecutive_of(spec):.3g} s)")):
        d = rows[rows["procedure"] == method]
        if not len(d):
            continue
        add(f"  {title}")
        smallest = [("smallest possible p", [_p(v) for v in d["p_smallest"]])] if method == CLUSTER else []
        add(_columns(d, names(d) + smallest + [("periods", [_text(v) or ("none" if n else "not tested") for v, n in zip(d["periods"], d["n_arrangements"])])]))
        add("")


def _time_response_lines(add, results):
    """Where the responses of one set of recordings differ from their baseline."""
    spec = results.spec
    rows = _time_rows(results, BASELINE)
    if not len(rows):
        return
    add("TIME-RESOLVED: where the response differs from its baseline (times outside the baseline window)")
    _time_tables(add, spec, rows, lambda d: [("animal", [str(v) for v in d["subject"]]), ("marker", [str(v) for v in d["marker"]]),
                                             ("units", [f"{int(n)} {u}s" for n, u in zip(d["n_a"], d["unit_kind"])])])


def _time_level_lines(add, results):
    """Where the levels of the compared factor differ."""
    spec = results.spec
    rows = _time_rows(results, LEVEL)
    if not len(rows):
        return
    _banner(add, f"TIME-RESOLVED COMPARISONS: where the levels of {spec.compare} differ (times outside the baseline window)")
    add("'above' means the first level of the comparison is the higher one.")
    add("")

    def names(d):
        where = [_text(v) for v in d["stratum"]]
        return [("where", None if all(v == ALL for v in where) else where), ("animal", [str(v) for v in d["subject"]]),
                ("marker", [str(v) for v in d["marker"]]), ("comparison", [f"{a} - {b}" for a, b in zip(d["level_a"], d["level_b"])]),
                ("units", [f"{int(a)} {u}s" if u == "animal" else f"{int(a)} / {int(b)} {u}s" for a, b, u in zip(d["n_a"], d["n_b"], d["unit_kind"])])]

    _time_tables(add, spec, rows, names)


def _note_lines(add, notes, title):
    if notes:
        add(title)
        for n in notes:
            add(f"  [{n['level']}] {n['text']}")
        add("")


def _results_lines(add, results):
    """The trials and the results of one set of recordings: a group's, or one cell's."""
    spec = results.spec
    subjects = _subjects(spec)
    trials = results.trials
    add("TRIALS")
    if len(trials):
        table = trials.pivot_table(index="subject", columns="marker", values="trial", aggfunc="count", fill_value=0)
        table = table.reindex(index=[s for s in subjects if s in table.index],
                              columns=[m for m in spec.markers if m in table.columns])
        overlap = trials.groupby("marker")["overlap"].mean()
        add("  Trials per subject (all with a full window inside the recording" + (", a subject's sessions together):" if len(spec.subjects) > len(subjects) else "):"))
        add("\n".join("  " + line for line in table.to_string().splitlines()))
        add("  Share of trials whose window shares samples with a neighbouring trial's: "
            + ", ".join(f"{m} {overlap[m]:.0%}" for m in spec.markers if m in overlap.index))
        skipped = {m: n for m, n in results.excluded.items() if n}
        if skipped:
            add("  Events left out because their window is not fully inside the recording: "
                + ", ".join(f"{m} {n}" for m, n in skipped.items()))
    else:
        add("  No trials.")
    add("")

    add("RESULTS")
    _measure_lines(add, results)
    _time_response_lines(add, results)


def _measure_lines(add, results):
    spec = results.spec
    for measure in spec.metrics:
        label = METRIC_LABELS[measure]
        add("")
        add(f"{label} ({measure_units(measure, spec.signal)})")
        add("-" * (len(label) + len(measure_units(measure, spec.signal)) + 3))
        d = results.descriptives
        d = d[d["measure"] == measure] if len(d) else d
        add("  Mean of the subject means, by marker:")
        if len(d):
            d = d.assign(**{c: [_num(v) for v in d[c]] for c in ("mean_of_subject_means", "sem", "ci_low", "ci_high")})
        add(_table(d, ["marker", "n_subjects", "n_trials", "mean_of_subject_means", "sem", "ci_low", "ci_high"],
                   ["marker", "subjects", "trials", "mean", "SEM", "95% CI low", "95% CI high"], indent=4).rstrip("\n"))
        for basis, title in (("trials", "Trial-level mixed model"), ("means", "Check on subject means")):
            m = results.models[(results.models["measure"] == measure) & (results.models["basis"] == basis)] if len(results.models) else results.models
            add("")
            if not len(m) or m.iloc[0]["status"] != "fitted":
                add(f"  {title}: not fitted (see the notes below).")
                continue
            info = m.iloc[0]
            add(f"  {title}: {info['formula']}, random effects: {info['random_effects']}; "
                f"{int(info['n_observations']):,} values from {int(info['n_subjects'])} subjects")
            om = results.omnibus[(results.omnibus["measure"] == measure) & (results.omnibus["basis"] == basis)] if len(results.omnibus) else results.omnibus
            if len(om):
                o = om.iloc[0]
                text = f"    Effect of marker: F({int(o['df1'])}, {_num(o['df2'])}) = {_num(o['F'])}, {_peq(o['p_F'])}"
                add(text + f"  (Wald chi2({int(o['df1'])}) = {_num(o['chi2'])}, {_peq(o['p_chi2'])})")
            fe = results.fixed_effects[(results.fixed_effects["measure"] == measure) & (results.fixed_effects["basis"] == basis)] if len(results.fixed_effects) else results.fixed_effects
            if int(info["n_markers"]) == 1 and len(fe):
                r = fe.iloc[0]
                if np.isfinite(r["p_t"]):
                    add(f"    {r['term']} against zero: estimate {_num(r['estimate'])}, 95% CI [{_num(r['ci_low'])}, "
                        f"{_num(r['ci_high'])}], t({_num(r['df'])}) = {_num(r['t'])}, {_peq(r['p_t'])}")
                else:
                    add(f"    {r['term']}: {_num(r['estimate'])}, 95% CI [{_num(r['ci_low'])}, {_num(r['ci_high'])}] "
                        "(not tested against zero: there is no null value for this measure)")
            pw = results.pairwise[(results.pairwise["measure"] == measure) & (results.pairwise["basis"] == basis)] if len(results.pairwise) else results.pairwise
            if len(pw):
                add(f"    Pairwise comparisons, p adjusted by {CORRECTION_LABELS.get(spec.correction, spec.correction)}"
                    f" (significant at {spec.alpha:g}: marked *):")
                shown = pw.assign(pair=pw["marker_a"] + " - " + pw["marker_b"],
                                  flag=np.where(pw["significant"], "*", ""),
                                  ci=[f"[{_num(a)}, {_num(b)}]" for a, b in zip(pw["ci_low"], pw["ci_high"])],
                                  tt=[f"t({_num(df)}) = {_num(t)}" for df, t in zip(pw["df"], pw["t"])],
                                  p=[_p(v) for v in pw["p_t"]], padj=[_p(v) for v in pw["p_adjusted"]],
                                  diff=[_num(v) for v in pw["difference"]])
                add(_table(shown, ["pair", "diff", "ci", "tt", "p", "padj", "flag"],
                           ["comparison", "difference", "95% CI", "statistic", "p", "p adjusted", ""]).rstrip("\n"))
            var = results.variance[(results.variance["measure"] == measure) & (results.variance["basis"] == basis)] if len(results.variance) else results.variance
            if len(var):
                add("    Variance: " + "; ".join(f"{r['component']} {_num(r['variance'])} ({r['share_of_total']:.0%})"
                                                  for _, r in var.iterrows()))
    add("")


def _baseline_text(spec):
    """The sentence on how a trial was baseline-corrected: by the mean (or the median, if the pipeline says so) of the baseline window, and for the z-score
    divided by its spread."""
    window = f"{spec.baseline[0]:g} to {spec.baseline[1]:g} s"
    median = (spec.pipeline or {}).get("zscore.statistic") == "median_mad"
    if spec.region_baseline:
        divided = "" if spec.signal != "zscore" else " and divided by 1.4826 x its median absolute deviation" if median else " and divided by its SD"
        return (f"Every trial of a recording was baseline-corrected with the {'median' if median else 'mean'} of one region of that recording's dF/F, "
                f"chosen by hand in each recording (listed in the report), the same for all its events{divided}"
                + ("." if median else " (the region's statistics winsorised at 5 robust SDs)."))
    if median:
        return (f"Each trial was baseline-corrected with the median of {window}" + (" and divided by 1.4826 x the baseline's median absolute deviation" if spec.signal == "zscore" else "") + ".")
    return (f"Each trial was baseline-corrected with the mean of {window}" + (" and divided by the baseline SD" if spec.signal == "zscore" else "")
            + " (baseline statistics winsorised at 5 robust SDs).")


def _methods(results):
    spec = results.spec
    sw = results.software
    k = len(spec.markers)
    n_subjects, n_recordings = len(_subjects(spec)), len(spec.subjects)
    what = (f"Photometry recordings from {n_subjects} subjects" if n_recordings == n_subjects
            else f"{n_recordings} photometry recordings from {n_subjects} subjects")
    text = [
        f"{what} were processed as follows: {processing_text(spec.pipeline, spec.regression_method)}"
        + (f". The dF/F was then smoothed with a {spec.smooth_seconds:g} s moving average." if spec.smooth_seconds > 0 else "."),
        f"For every occurrence of each marker ({', '.join(spec.markers)}) a window from {spec.pre:g} s before to "
        f"{spec.post:g} s after the event was taken; events whose window extended beyond the recording were excluded. "
        + _baseline_text(spec),
        f"In the response window ({spec.response[0]:g} to {spec.response[1]:g} s) the following were computed per trial: "
        + ", ".join(METRIC_LABELS[m] if METRIC_LABELS[m].isupper() else METRIC_LABELS[m].lower() for m in spec.metrics)
        + f" (AUC by the trapezoidal rule; peak = {_DIRECTION_TEXT[spec.peak_direction]}; "
        f"decay time = time from the peak to {spec.decay_fraction:.0%} of it, by linear interpolation).",
    ]
    if k >= 2:
        text.append(
            "Each measure was analysed with a linear mixed-effects model (statsmodels "
            f"{sw.get('statsmodels', '')} MixedLM, restricted maximum likelihood) with marker as a fixed effect and random "
            "intercepts for subject and for subject x marker. Tests use subject-based degrees of freedom (n - 1 for "
            "a contrast between two markers, (k - 1)(n - 1) for the omnibus F test of marker). All pairwise comparisons "
            f"between markers were corrected with {CORRECTION_LABELS.get(spec.correction, spec.correction)} "
            f"(alpha = {spec.alpha:g}). As a check that does not assume independent trials, each analysis was repeated on "
            "subject x marker means with subject as a random effect.")
    else:
        text.append(
            "Each measure was summarised with a linear mixed-effects model with a random intercept for subject "
            f"(statsmodels {sw.get('statsmodels', '')} MixedLM, REML). The AUC and mean amplitude were tested against zero "
            "with t tests on the model's intercept using n - 1 subject-based degrees of freedom; the peak, latency and decay "
            "time have no null value to test against and are reported as estimates with 95% intervals.")
    text.extend(_design_methods(spec))
    text.extend(_comparison_methods(results))
    text.extend(_time_methods(results))
    return "\n".join("  " + line for line in "\n\n".join(text).splitlines())


def _time_methods(results):
    """The sentences on the time-resolved tests."""
    spec = results.spec
    settings = settings_of(spec)
    if not settings.on or not _have(results.time_tests):
        return []
    levels = len(_time_rows(results, LEVEL)) > 0
    where = "at every time point of the window" if spec.region_baseline else f"at every time point outside the baseline window ({spec.baseline[0]:g} to {spec.baseline[1]:g} s)"
    out = [f"The mean traces were also tested {where}. "
           "Against baseline, the units were animals (each animal's trace over all its trials)"
           + (" and, within an animal, its sessions" if any(u == "session" for u in _time_rows(results, BASELINE)["unit_kind"]) else "") + "."]
    if settings.cluster:
        out.append(f"We used {cluster_method_text(settings)}; for a response against baseline a rearrangement flipped the signs of whole units, and the "
                   "family corrected over was the markers.")
        if levels:
            n = len(factor_levels(spec.subjects).get(spec.compare, []))
            out.append(f"The levels of {spec.compare} were compared in the same way: within an animal by dealing the sessions of two levels into them again, "
                       "across animals by flipping the signs of each animal's difference between its mean traces in the two"
                       + (f"; each pair's p was multiplied by the {n * (n - 1) // 2} pairs" if n > 2 else "") + ".")
    if settings.bootstrap:
        out.append(f"Responses against baseline were also described by {bootstrap_method_text(settings, spec.alpha, consecutive_of(spec))}.")
    return [" ".join(out)]


def _design_methods(spec):
    """The sentences on a design: the cells analysed apart, and sessions pooled."""
    factors = factor_names(spec.subjects)
    places = [(s["subject"], cell_label(s, factors)) for s in spec.subjects]
    out = []
    if factors:
        n = len(dict.fromkeys(cell for _subject, cell in places))
        out.append(f"Recordings were grouped by {' and '.join(factors)}, and each of the {n} combinations was analysed on its own as described"
                   + (f"; the levels of {spec.compare} were then compared as below." if spec.compare else "; no comparison between combinations was made."))
    if len(set(places)) < len(places):
        out.append("Where a subject had more than one recording (session)" + (" in a combination" if factors else "")
                   + ", its trials were pooled: the tests count subjects, not sessions or trials.")
    return [" ".join(out)] if out else []


def _comparison_methods(results):
    """The sentences on the comparisons of a factor's levels and of sessions."""
    spec = results.spec
    correction = CORRECTION_LABELS.get(spec.correction, spec.correction)
    out = []
    if spec.compare and (_have(results.comparisons_within) or _have(results.comparisons_across)):
        others = [f for f in factor_names(spec.subjects) if f != spec.compare]
        out.append(f"The levels of {spec.compare} were compared" + (f" within each combination of {' and '.join(others)}" if others else "")
                   + ", with every recording (session) summarised by the mean of its trials. Within each animal, the sessions of two levels were compared by a "
                   f"two-sided permutation test on the difference of their means (exact up to {EXACT_LIMIT:,} arrangements), with Hedges' g as the effect size. "
                   "Across animals, each animal's mean over its sessions in a level was compared by paired t tests and exact sign-flip permutation tests, "
                   "by repeated-measures ANOVA (level x marker where there were several markers; Greenhouse-Geisser correction), and trials were also "
                   f"analysed with a linear mixed-effects model with random intercepts for subject and for subject x {spec.compare} (subject-based degrees of "
                   f"freedom). p values were corrected with {correction} within an animal (or across animals) and measure, over markers and pairs of levels. "
                   "An animal's trace in a level is the mean of its sessions' traces (SEM over sessions); the animals' together is the mean of theirs "
                   "(SEM over animals).")
    if _have(results.session_trends) or _have(results.session_pairs):
        out.append("Changes across sessions were described by the slope of the session means on the session number (within an animal, a permutation test over "
                   "the session order; across animals, a one-sample t test on the slopes) and by paired t tests between sessions "
                   f"({correction}-corrected).")
    return [" ".join(out)] if out else []
