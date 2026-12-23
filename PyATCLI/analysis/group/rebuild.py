"""
analysis/group/rebuild.py
-------------------------
A group analysis's GroupResults put back together from its tables: the ones `run_analysis` / run_group_analysis return, or the CSVs written to the
group's folder read back (results.open_results). What a viewer needs to show a result that is no longer in memory: the report is written from
a GroupResults (report.report_text), and so are the figures.
"""

import os
from dataclasses import replace

import numpy as np
import pandas as pd

from . import GroupSpec
from .compare import COMPARISON_FRAMES
from .design import cell_label, cells as design_cells, factor_names
from .report import CSV_NAMES
from .stats import FRAME_NAMES, GroupResults

_FRAME_BY_STEM = {os.path.splitext(filename)[0]: frame for frame, filename in CSV_NAMES.items()}
_WHOLE_DESIGN_FRAMES = (*COMPARISON_FRAMES, "session_traces", "comparison_traces")        # (the whole design's, not a cell's)


def _frames(tables):
    """{frame name: DataFrame} from tables keyed either by frame name (a result in memory) or by the stem of the CSV file it was written to
    (a folder read back)."""
    return {_FRAME_BY_STEM.get(key, key): table for key, table in tables.items()}


def _ordered(values):
    return list(dict.fromkeys(values))


def results_from_tables(tables, parameters=None, notes=None, software=None):
    """A GroupResults rebuilt from a group analysis's tables. `parameters` is the analysis's GroupSpec as a dict (its settings file holds it);
    without it the spec is inferred from the tables (the markers, subjects and measures in them, default windows). `notes` ([{"level",
    "measure", "text"}, ...]) and `software` are what the analysis said and ran on, which no table holds: given, the report of the rebuilt
    results reads as the original's. None if these are not a group analysis's tables (no mean traces and no subject means).
    The tables of a design with factors (they have a "cell" column) give a result with its `cells` put back as well."""
    frames = _frames(tables)
    traces_table = frames.get("mean_traces")
    means = frames.get("subject_means")
    if traces_table is None and means is None:
        return None
    source = traces_table if traces_table is not None else means
    given = bool(parameters and parameters.get("markers"))
    if given:
        spec = GroupSpec.from_dict(parameters)
    else:
        spec = GroupSpec(group_name="Group analysis", subjects=[{"subject": s, "folder": ""} for s in _ordered(source["subject"])],
                         markers=_ordered(source["marker"]), metrics=_ordered(means["measure"]) if means is not None else ["auc"])
    if "cell" in source.columns:
        return _with_cells(spec, frames, notes, software, given)
    return _one(spec, frames, notes, software)


def _grid(traces_table):
    if traces_table is None or not len(traces_table):
        return None
    return np.sort(traces_table["time"].astype(float).unique())


def _one(spec, frames, notes, software):
    """The GroupResults of one set of recordings (a whole group without factors, or one cell) from its tables."""
    traces_table = frames.get("mean_traces")
    traces, grid = {}, None
    if traces_table is not None and len(traces_table):
        grid = np.sort(traces_table["time"].astype(float).unique())
        for (subject, marker), g in traces_table.groupby(["subject", "marker"], sort=False):
            g = g.sort_values("time")
            traces.setdefault(subject, {})[marker] = {"n": int(g["n_trials"].iloc[0]), "mean": g["value"].to_numpy(float)}
    extra = {name: frames.get(name, pd.DataFrame()) for name in FRAME_NAMES}
    results = GroupResults(spec=spec, trials=frames.get("trials", pd.DataFrame()), traces=traces, trace_grid=grid, **extra)
    if notes is not None:
        results.notes = [dict(n) for n in notes]
    if software is not None:
        results.software = dict(software)
    return results


def _with_cells(spec, frames, notes, software, given):
    """A design with factors: each cell's results from its rows, and the joined results holding them."""
    source = frames["mean_traces"] if frames.get("mean_traces") is not None else frames["subject_means"]
    factors = factor_names(spec.subjects)
    if not given or not factors:                              # no settings: the factors are the columns between "cell" and the table's own
        columns = list(frames.get("subject_means", source).columns)
        end = columns.index("subject") if "subject" in columns else 1
        factors = columns[columns.index("cell") + 1:end]
        entries = []
        for (cell, subject), rows in source.groupby(["cell", "subject"], sort=False):
            entries.append({"subject": subject, "folder": "", "factors": {f: str(rows[f].iloc[0]) for f in factors if f in rows}})
        spec = replace(spec, subjects=entries)
        factors = factor_names(entries)
    grid = _grid(frames.get("mean_traces"))
    by_cell = {}
    for label, entries in design_cells(spec.subjects).items():
        own = {}
        for name, table in frames.items():
            if table is None or "cell" not in table.columns or name in _WHOLE_DESIGN_FRAMES:
                continue
            rows = table[table["cell"].astype(str) == label]
            if name != "trials":                              # (a cell's own tables do not repeat what it is; its trials say it as they were written)
                rows = rows.drop(columns=[c for c in ("cell", *factors) if c in rows.columns])
            own[name] = rows.reset_index(drop=True)
        cell_spec = replace(spec, subjects=entries, group_name=f"{spec.group_name}: {label}")
        said = None
        if notes is not None:
            said = [dict(n, text=n["text"] if n.get("loading") else n["text"].removeprefix(f"{label}: ")) for n in notes if n.get("cell") == label]
            said = [{k: v for k, v in n.items() if k != "cell"} for n in said]
        by_cell[label] = _one(cell_spec, own, said, software)
    extra = {name: frames.get(name, pd.DataFrame()) for name in FRAME_NAMES}
    results = GroupResults(spec=spec, trials=frames.get("trials", pd.DataFrame()), traces={}, trace_grid=grid, cells=by_cell, **extra)
    if notes is not None:
        results.notes = [dict(n) for n in notes]
    if software is not None:
        results.software = dict(software)
    return results
