"""
analysis/group/run.py
-----------------------
Runs a group analysis end to end, headless: each recording of the spec is loaded (processed to dF/F,
its saved splices replayed, its saved markers put on top), its trials cut and measured, the models
fitted on all of them together (trials.extract_group_trials, stats.fit_group_models), and
the tables and report written (report.write_group_results). Also reads and writes the group's
settings file — analysis_settings.json, the spec plus what was in the recordings — which is what makes
a group analysis repeatable: run_group_analysis(GroupSpec.from_dict(spec_from_that_file)).

Recordings are handled one at a time and dropped again, so a large group never has more than one
recording's signal in memory. Figures are not drawn here (this library has no plotting); a caller that
wants them passes `extra_writers`.

A group with a design (design.py: factors, or animals recorded more than once) is run the same way. A
subject's recordings in one cell are put together (all their trials, and their mean traces weighted by
the trials in each) and the table session_means keeps them apart; with factors, every cell is analysed
on its own (fit_group_models once per cell) and the results hold both the cells and their tables joined.
Then the levels of spec.compare, and the sessions, are compared (compare.add_comparisons).
With spec.time_tests the mean traces are tested point by point too: each set's responses against baseline with its models, then the levels (timetests.py).
"""

import json
import os
from dataclasses import replace
from datetime import datetime

import pandas as pd

from ... import provenance
from ...markers import group_markers_by_name
from ...pipeline import defaults as pipeline_defaults
from ...progress import Plan
from ...recording import load_tdt_recording, normalized_signal
from ..zscore_peth import NoBaselineRegion, uses_region, zscore_options
from . import GroupSpec
from .compare import add_comparisons
from .design import assign_sessions, cell_label, cells as design_cells, factor_names, is_designed, recording_labels
from .overlays import comparison_traces, session_traces
from .report import write_group_results
from .scan import REGION_OPTIONS, saved_region
from .stats import FRAME_NAMES, GroupResults, fit_group_models, session_means
from .timetests import add_level_tests, response_tests, settings_of, time_notes
from .trials import TRIAL_COLUMNS, extract_group_trials

GROUP_SETTINGS_FILENAME = "analysis_settings.json"
ACROSS_CELLS_NOTE = ("Each cell of the design is analysed on its own: markers are compared within a cell. Nothing here compares one cell with "
                     "another.")
COMPARED_CELLS_NOTE = "Each cell of the design is analysed on its own (markers are compared within a cell); the levels of {factor} are compared under COMPARISONS."


def recording_regions(spec):
    """The baseline region of every recording of a spec, in the order of spec.subjects: (from, to) in seconds of the recording as recorded, or None where
    there is none. A recording's entry "region" comes first, then a region in spec.pipeline (the same times for all), then the one saved with it."""
    shared = tuple((spec.pipeline or {}).get(name) for name in REGION_OPTIONS)
    out = []
    for entry in spec.subjects:
        if entry.get("region") is not None:
            out.append(tuple(float(v) for v in entry["region"]))
        elif None not in shared:
            out.append(shared)
        else:
            out.append(saved_region(str(entry.get("folder", ""))))
    return out


def with_regions(spec, require=True):
    """For a spec that corrects against a baseline region of each recording: the same spec with every recording's region written in its entry, so that the
    group is processed, recorded and reproduced with those. NoBaselineRegion naming every recording that has none (unless `require` is False: they stay
    without). A spec that does not use regions comes back as it is."""
    if not spec.region_baseline:
        return spec
    regions = recording_regions(spec)
    missing = [label for label, region in zip(recording_labels(spec.subjects), regions) if region is None]
    if missing and require:
        raise NoBaselineRegion("every recording needs its baseline region first; none has been chosen for: " + ", ".join(missing))
    entries = [entry if region is None else {**entry, "region": [float(v) for v in region]} for entry, region in zip(spec.subjects, regions)]
    return replace(spec, subjects=entries)


def load_group_recording(folder, regression_method="ols", store_labels=None, progress=None, pipeline=None):
    """
    Loads one recording for group analysis exactly the way the single-recording analyses see it,
    without a window: TDT block processed to dF/F, the recording's saved splices replayed (Cut Out
    re-fits the dF/F, as in the app), its saved markers put on top, and the events grouped by name
    with Event PETH's own grouping. The signal handed back is the normalized dF/F, the trace every
    analysis uses.

    Returns a dict with
        x, y      the time axis and the normalized dF/F after any saved splices
        fs        sampling rate in Hz
        groups    {marker name: sorted event times}, as Event PETH lists them
        n_splices how many saved splices were applied
        region    where `pipeline` asks for a baseline region (zscore.reference recording_region): that region on x's time axis (the splices applied to it),
                  or None where the recording has none; else None
        warnings  saved files that could not be read (the recording is then used without them), and any pipeline options the recording has saved for itself
                  that `pipeline` did not choose (they are used: the group is not processed the way it was asked to be)
    `pipeline` is {option name: value}: pipeline options (pipeline.py) to process the recording with, on top of the ones saved for it.
    Raises ValueError if the folder is not a readable TDT block.
    """
    loaded = load_tdt_recording(folder, regression_method=regression_method, progress=progress, pipeline=pipeline or None)
    cache = loaded["cache"]
    _key, _label, y = normalized_signal(cache)
    warnings = list(loaded["warnings"])
    defaults = pipeline_defaults()
    own = {name: value for name, value in (cache.get("pipeline") or {}).items()
           if name not in (pipeline or {}) and name not in REGION_OPTIONS and value != defaults.get(name)}
    if own:
        warnings.append("processed with the pipeline options saved for this recording: " + ", ".join(f"{name} = {value}" for name, value in own.items()))
    region = None
    if pipeline and uses_region(pipeline):
        options = zscore_options(cache)                                      # (the region moved onto the axis the saved splices leave)
        if None not in (options[name] for name in REGION_OPTIONS):
            region = tuple(options[name] for name in REGION_OPTIONS)
    return {"x": cache["x"], "y": y, "fs": cache["fs"],
            "groups": group_markers_by_name(cache, store_labels),
            "n_splices": len(loaded["splices"]), "warnings": warnings, "region": region}


def run_group_analysis(spec, out_dir=None, progress=None, load=load_group_recording, extra_writers=()):
    """
    The whole analysis for `spec` (a GroupSpec). If `out_dir` is given the tables and the report are
    written there (write_group_results), then each of `extra_writers` — callables
    f(results, out_dir) -> list of paths written — runs (the app draws and saves its figures this way).

    `load(folder, regression_method, store_labels, progress[, pipeline=spec.pipeline])` returns what load_group_recording
    returns (it is given `pipeline` only when the spec has some); it is a parameter so the analysis can be run on recordings that are not TDT blocks on
    disk (and so the tests can). Raises RuntimeError naming the recording if one cannot be
    loaded: leaving one out silently would change the group, so the person is told and can leave it
    out on purpose instead.

    Returns the GroupResults; with factors in the design, its `cells` holds each cell's own.
    """
    entries = list(spec.subjects)
    designed = is_designed(entries)
    if designed:
        entries = assign_sessions(entries)                  # (the ones without a number get one, in the order listed)
        spec = replace(spec, subjects=entries)
    spec = with_regions(spec)                               # (a baseline region of each recording: every one known before any is loaded)
    entries = list(spec.subjects)
    factors = factor_names(entries)
    labels = recording_labels(entries)
    stages = [(f"rec{i}", 1.0) for i in range(len(entries))] + [("models", 1.5), ("writing", 0.3)]
    plan = Plan(progress, stages)

    parts, grid = [], None
    for i, s in enumerate(entries):
        name, folder, label = s["subject"], s["folder"], labels[i]
        report = plan.sub(f"rec{i}")

        def relay(fraction, message="", _name=label):
            if report is not None:
                report(fraction, f"{_name}: {message}" if message else _name)

        plan.begin(f"rec{i}", f"Loading {label} ({i + 1} of {len(entries)})")
        try:
            pipeline = dict(spec.pipeline or {})
            if spec.region_baseline:
                pipeline.update(zip(REGION_OPTIONS, s["region"]))
            options = {"pipeline": pipeline} if pipeline else {}
            data = load(folder, spec.regression_method, spec.store_labels, relay if report is not None else None, **options)
        except Exception as e:
            raise RuntimeError(f"Could not load '{label}' ({folder}): {e}") from e
        region = (data.get("region") or s["region"]) if spec.region_baseline else None
        try:
            out = extract_group_trials(data["x"], data["y"], data["groups"], spec, subject=name, recording=folder, region=region)
        except NoBaselineRegion as e:
            raise NoBaselineRegion(f"'{label}': {e}") from e
        trials = out["trials"]
        if designed:
            columns = {"session": s["session"], **{f: s["factors"][f] for f in factors}}
            if factors:
                columns["cell"] = cell_label(s, factors)
            trials = trials.assign(**columns)
        notes = [{"level": "warning", "measure": "", "text": f"{label}: {w}", **({"loading": True} if designed else {})}
                 for w in data.get("warnings", [])]
        parts.append({"entry": s, "trials": trials, "traces": out["traces"], "excluded": out["excluded"], "notes": notes})
        grid = out["grid"]
        del data, out                                       # the signal is not needed again: free it before the next one

    plan.begin("models", "Fitting models")
    if factors:
        results = _analyse_cells(spec, parts, grid, plan.sub("models"))
    else:
        results = _analyse(spec, parts, grid, designed, plan.sub("models"))
    if designed:
        results.session_traces = session_traces(spec, parts, grid)
        add_comparisons(results)
        results.comparison_traces = comparison_traces(results)
    if settings_of(spec).on:
        if designed:
            add_level_tests(results)
        results.notes = results.notes + time_notes(results)

    if out_dir:
        plan.begin("writing", "Writing the tables and the report")
        results.files = write_group_results(results, out_dir)
        for writer in extra_writers:
            results.files += list(writer(results, out_dir))
    plan.done()
    return results


def _pool_traces(parts):
    """{subject: {marker: {"n", "mean"}}}: a subject's recordings together, their mean traces averaged with the number of trials in each as the weight."""
    by_subject = {}
    for part in parts:
        by_subject.setdefault(part["entry"]["subject"], []).append(part["traces"])
    out = {}
    for subject, several in by_subject.items():
        if len(several) == 1:
            out[subject] = several[0]
            continue
        pooled = {}
        for marker in dict.fromkeys(m for traces in several for m in traces):
            have = [traces[marker] for traces in several if marker in traces]
            n = sum(t["n"] for t in have)
            mean = sum(t["n"] * t["mean"] for t in have if t["n"]) / n if n else have[0]["mean"]
            pooled[marker] = {"n": n, "mean": mean}
        out[subject] = pooled
    return out


def _excluded(markers, counts):
    total = {m: 0 for m in markers}
    for one in counts:
        for marker, n in one.items():
            total[marker] = total.get(marker, 0) + n
    return total


def _analyse(spec, parts, grid, designed, progress):
    """The models for one set of recordings (a whole group without factors, or one cell of a design): all their trials together."""
    trials = pd.concat([p["trials"] for p in parts], ignore_index=True) if parts else pd.DataFrame(columns=TRIAL_COLUMNS)
    enough = not designed or len({p["entry"]["subject"] for p in parts}) >= 2
    results = fit_group_models(trials, spec, progress=progress, traces=_pool_traces(parts), trace_grid=grid,
                               excluded=_excluded(spec.markers, [p["excluded"] for p in parts]), fit=enough)
    if designed:
        results.session_means = session_means(trials, list(spec.metrics), list(spec.markers))
    if settings_of(spec).on:
        for name, table in response_tests(spec, results.traces, grid, parts if designed else ()).items():
            setattr(results, name, table)
    results.notes = [n for p in parts for n in p["notes"]] + results.notes
    return results


def _analyse_cells(spec, parts, grid, progress):
    """Every cell of a design analysed on its own, and the cells' tables joined into one set, each row marked with its cell and factor levels."""
    factors = factor_names(spec.subjects)
    groups = design_cells(spec.subjects)
    plan = Plan(progress, [(label, 1.0) for label in groups])
    by_cell = {}
    for label, entries in groups.items():
        plan.begin(label, f"Fitting models: {label}")
        own = [p for p in parts if cell_label(p["entry"], factors) == label]
        by_cell[label] = _analyse(replace(spec, subjects=entries, group_name=f"{spec.group_name}: {label}"), own, grid, True, plan.sub(label))
    plan.done()
    return join_cells(spec, by_cell, grid)


def join_cells(spec, by_cell, grid):
    """The GroupResults of a design with factors from the GroupResults of its cells ({label: results}): every table with the cells' rows one after the other,
    marked by "cell" and a column per factor; the notes with their cell; the traces left in the cells."""
    factors = factor_names(spec.subjects)
    levels = {label: results.spec.subjects[0]["factors"] for label, results in by_cell.items()}
    tables = {}
    for name in FRAME_NAMES:
        pieces = []
        for label, results in by_cell.items():
            table = getattr(results, name)
            if table is None or not len(table):
                continue
            marks = {"cell": label, **{f: levels[label][f] for f in factors}}
            table = table.drop(columns=[c for c in marks if c in table.columns])
            for position, (column, value) in enumerate(marks.items()):
                table.insert(position, column, value)
            pieces.append(table)
        tables[name] = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    trials = [results.trials for results in by_cell.values() if len(results.trials)]
    notes = []
    for label, results in by_cell.items():
        for n in results.notes:
            notes.append(dict(n, cell=label, text=n["text"] if n.get("loading") else f"{label}: {n['text']}"))
    if len(by_cell) > 1:
        notes.append({"level": "info", "measure": "", "text": COMPARED_CELLS_NOTE.format(factor=spec.compare) if spec.compare else ACROSS_CELLS_NOTE})
    first = next(iter(by_cell.values()))
    return GroupResults(spec=spec, trials=pd.concat(trials, ignore_index=True) if trials else first.trials, traces={}, trace_grid=grid,
                        excluded=_excluded(spec.markers, [r.excluded for r in by_cell.values()]), notes=notes, software=first.software,
                        cells=by_cell, **tables)


def write_group_settings(group_dir, spec, scans, app=None):
    """Writes the group's analysis settings (the spec, and a summary of each recording used) to
    <group_dir>/analysis_settings.json, creating the folder; returns the file's path.

    `app` names the program doing the writing, e.g. {"name": "PyAT", "version": "3.2.0"} — recorded
    with this library's own version, since both decide the numbers. The file is also a provenance record, so
    `reproduce` can run it again; each recording carries the digest of its files at that time."""
    from ... import __version__ as library_version

    spec = with_regions(spec, require=False)                    # (what is saved with a recording now is written down with the group)
    entries = {s["folder"]: s for s in spec.subjects}
    recordings = []
    for sc in scans:
        if sc["folder"] not in entries:
            continue
        entry = entries[sc["folder"]]
        recordings.append({
            "subject": entry["subject"], **{k: entry[k] for k in ("factors", "session") if k in entry},
            "folder": sc["folder"], "block_name": sc["block_name"],
            "start_time": sc["start_time"], "events_per_marker": {m: len(t) for m, t in sc["groups"].items()},
            "saved_splices_applied": sc["n_splices"], "saved_markers": sc["n_saved_markers"],
        })
    for r in recordings:
        r["digest"] = provenance.file_fingerprint(r["folder"]).get("digest")
    doc = {
        "app": {**(app or {"name": "PyATCLI"}), "library_version": library_version},
        "created": datetime.now().isoformat(timespec="seconds"),
        "spec": spec.to_dict(),
        "recordings": recordings,
        # The same file is a provenance record (provenance.py): reproduce.reproduce() and `python -m PyATCLI
        # reproduce` replay it, and the versions it was written with are checked against the ones running.
        "schema": provenance.SCHEMA_VERSION,
        "kind": "group_analysis",
        "software": provenance.software_versions(app),
        "pipeline": provenance.pipeline_parameters(spec.regression_method, spec.pipeline or None),
        "analysis": {"type": "group_analysis", "parameters": spec.to_dict()},
    }
    os.makedirs(group_dir, exist_ok=True)
    path = os.path.join(group_dir, GROUP_SETTINGS_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    return path


def read_group_settings(path):
    """Reads an analysis_settings.json back: returns (GroupSpec, the whole document). `path` may be
    the file or the group's folder."""
    if os.path.isdir(path):
        path = os.path.join(path, GROUP_SETTINGS_FILENAME)
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    return GroupSpec.from_dict(doc["spec"]), doc
