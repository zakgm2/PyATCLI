"""
analysis/group/overlays.py
--------------------------
What the figures of a group with a design are drawn from, and the traces as matrices to take elsewhere. Worked out here so that a window that draws them, a
script and the data beside a picture all give the same numbers.

    session_traces       every recording's mean trace (over its valid trials), long format
    comparison_traces    for the factor compared: per animal and stratum the mean of its sessions' traces in each level (SEM over sessions), and for the
                         animals together the mean of the animals' traces (SEM over animals), under the subject ALL_ANIMALS. Every session counts once,
                         however many trials it has, as it does in the tests (compare.py)
    comparison_points    every session mean with its stratum and level, and the animal's mean over its sessions in that level
    animal_matrix        animals x time: one row per animal (per cell, with factors) and marker, one column per time point
    recording_matrix     recordings x time: the same for every recording of a design
"""

import numpy as np
import pandas as pd

from .compare import ALL_ANIMALS, sides, with_sides
from .design import cell_label, factor_names

SESSION_TRACE_COLUMNS = ["subject", "session", "marker", "n_trials", "time", "value"]      # (with factors, "cell" and a column per factor before them)
COMPARISON_TRACE_COLUMNS = ["factor", "stratum", "subject", "marker", "level", "n", "time", "value", "sem"]
POINT_COLUMNS = ["stratum", "subject", "level", "session", "marker", "measure", "mean", "level_mean"]


def session_traces(spec, parts, grid):
    """Each recording's mean trace as a long table, from what run.py kept of each recording ({"entry", "traces": {marker: {"n", "mean"}}}). A recording with
    no valid trial of a marker has no rows for it."""
    factors = factor_names(spec.subjects)
    pieces = []
    for part in parts:
        entry = part["entry"]
        marks = {"cell": cell_label(entry, factors), **{f: entry["factors"][f] for f in factors}} if factors else {}
        for marker in spec.markers:
            trace = part["traces"].get(marker)
            if trace and trace["n"]:
                pieces.append(pd.DataFrame({**marks, "subject": entry["subject"], "session": entry["session"], "marker": marker,
                                            "n_trials": trace["n"], "time": grid, "value": trace["mean"]}))
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def _mean_sem(stack):
    """The mean and the standard error across the rows of a matrix (NaN standard error with one row)."""
    n = len(stack)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(stack.shape[1], np.nan)


def comparison_traces(results):
    """For a design that compares a factor: each animal's mean trace in each level (over its sessions), and the animals' together (subject ALL_ANIMALS).
    Empty without a factor compared or without the recordings' traces."""
    spec = results.spec
    table = results.session_traces
    if not spec.compare or table is None or not len(table):
        return pd.DataFrame()
    factor, levels, _others, strata = sides(spec)
    table = with_sides(table, spec)
    subjects = list(dict.fromkeys(str(s["subject"]) for s in spec.subjects))
    pieces = []
    for stratum in strata:
        for marker in spec.markers:
            here = table[(table["stratum"] == stratum) & (table["marker"] == marker)]
            for level in levels:
                own = here[here["level"] == level]
                animals, grid = [], None
                for subject in subjects:
                    sessions = [g.sort_values("time") for _s, g in own[own["subject"] == subject].groupby("session", sort=True)]
                    if not sessions:
                        continue
                    grid = sessions[0]["time"].to_numpy(float)
                    mean, sem = _mean_sem(np.vstack([g["value"].to_numpy(float) for g in sessions]))
                    animals.append(mean)
                    pieces.append(pd.DataFrame({"factor": factor, "stratum": stratum, "subject": subject, "marker": marker, "level": level,
                                                "n": len(sessions), "time": grid, "value": mean, "sem": sem}))
                if animals:
                    mean, sem = _mean_sem(np.vstack(animals))
                    pieces.append(pd.DataFrame({"factor": factor, "stratum": stratum, "subject": ALL_ANIMALS, "marker": marker, "level": level,
                                                "n": len(animals), "time": grid, "value": mean, "sem": sem}))
    return pd.concat(pieces, ignore_index=True)[COMPARISON_TRACE_COLUMNS] if pieces else pd.DataFrame()


def comparison_points(results):
    """Every session mean of a design that compares a factor, with its stratum and level and, as level_mean, the animal's mean over its sessions in that
    level (what the tests across animals use). Empty without a factor compared."""
    spec = results.spec
    means = results.session_means
    if not spec.compare or means is None or not len(means):
        return pd.DataFrame(columns=POINT_COLUMNS)
    table = with_sides(means, spec)
    table["level_mean"] = table.groupby(["stratum", "subject", "level", "marker", "measure"], sort=False)["mean"].transform("mean")
    return table[POINT_COLUMNS].reset_index(drop=True)


def _wide(rows):
    """[(marks, times, values)] as one table: a column per mark, then a column per time point (named by its seconds from the event)."""
    if not rows:
        return pd.DataFrame()
    names = [f"{t:.10g}" for t in rows[0][1]]
    marks = pd.DataFrame([m for m, _t, _v in rows])
    return pd.concat([marks, pd.DataFrame(np.vstack([v for _m, _t, v in rows]), columns=names)], axis=1)


def _animal_rows(results, marks):
    grid = results.trace_grid
    return [({**marks, "marker": marker, "subject": subject, "n_trials": trace["n"]}, grid, trace["mean"])
            for marker in results.spec.markers for subject, by_marker in results.traces.items()
            for trace in [by_marker.get(marker)] if trace and trace["n"]]


def animal_matrix(results):
    """Animals x time: each animal's mean trace (all its trials; per cell, with factors), one row per animal and marker, one column per time point."""
    if not results.cells:
        return _wide(_animal_rows(results, {}))
    factors = factor_names(results.spec.subjects)
    rows = []
    for label, cell in results.cells.items():
        levels = cell.spec.subjects[0]["factors"]
        rows += _animal_rows(cell, {"cell": label, **{f: levels[f] for f in factors}})
    return _wide(rows)


def recording_matrix(results):
    """Recordings x time, for a design: each recording's mean trace, one row per recording and marker. Empty for a plain group (its animals are its
    recordings: animal_matrix)."""
    table = results.session_traces
    if table is None or not len(table):
        return pd.DataFrame()
    keys = [c for c in table.columns if c not in ("time", "value")]
    rows = []
    for values, g in table.groupby(keys, sort=False):
        g = g.sort_values("time")
        rows.append((dict(zip(keys, values)), g["time"].to_numpy(float), g["value"].to_numpy(float)))
    return _wide(rows)
