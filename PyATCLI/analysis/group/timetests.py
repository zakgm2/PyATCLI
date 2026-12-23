"""
analysis/group/timetests.py
---------------------------
The time-resolved tests of a group analysis (GroupSpec.time_tests), on the mean traces: where in the window a response differs from its baseline, and where two
levels of the compared factor differ. The statistics are analysis/timewise.py's.

    response    per cell of a design (the whole group without factors)
                  across animals    each animal's trace (all its trials)
                  within an animal  its recordings (sessions), where it has two or more there
                by cluster-based permutation (signs flipped) and/or bootstrap interval; a family is the markers
    levels      for GroupSpec.compare, within each combination of the other factors, for every pair of its levels, by cluster-based permutation
                  within an animal  the sessions of the two levels, dealt into them again
                  across animals    each animal's mean trace in one level minus in the other, signs flipped
                a family is the markers; with more than two levels, each pair's p is multiplied by the number of pairs

Only times outside the baseline window are tested: every trace was set to zero there.

    time_tests      one row per test and marker: what it is against ("baseline" or another "level"), the procedure, the units, the smallest p they can give,
                    and the periods found
    time_clusters   every cluster of the permutation tests
    time_bands      the bootstrap intervals, point by point (against baseline only)
"""

import itertools

import numpy as np
import pandas as pd

from ...pipeline import PipelineOptions
from ..timewise import TimeTests, auto_consecutive_s, bootstrap_periods, cluster_test, least_units, outside, periods_text
from .compare import ALL_ANIMALS, sides, with_sides

TIME_FRAMES = ("time_tests", "time_clusters", "time_bands")
TIME_TEST_COLUMNS = ["against", "stratum", "subject", "marker", "level_a", "level_b", "procedure", "unit_kind", "n_a", "n_b", "n_arrangements",
                     "p_smallest", "n_periods", "periods"]
TIME_CLUSTER_COLUMNS = ["against", "stratum", "subject", "marker", "level_a", "level_b", "unit_kind", "start_s", "end_s", "sign", "mass", "p", "significant"]
TIME_BAND_COLUMNS = ["subject", "marker", "unit_kind", "n", "time", "mean", "lower", "upper", "excludes_zero", "sustained"]

BASELINE, LEVEL = "baseline", "level"                      # what a test is against
CLUSTER, BOOTSTRAP = "cluster permutation", "bootstrap"


def settings_of(spec):
    return TimeTests.from_dict(spec.time_tests)


def consecutive_of(spec):
    """The consecutive threshold of a group's bootstrap intervals in seconds: the one chosen, else the longer of the group's smoothing window and one period of
    the low-pass cutoff of its pipeline."""
    chosen = settings_of(spec).consecutive_s
    if chosen is not None:
        return float(chosen)
    options = PipelineOptions.from_dict(spec.pipeline or None)
    return auto_consecutive_s(spec.smooth_seconds, options["denoise.cutoff_hz"] if options["denoise.enabled"] else None)


def _table(rows, columns):
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame()


def _stack(units, markers, n_time):
    """markers x units x time from [{marker: {"n", "mean"}}, one per unit]; NaN where a unit has no trial of a marker."""
    out = np.full((len(markers), len(units), n_time), np.nan)
    for i, traces in enumerate(units):
        for k, marker in enumerate(markers):
            trace = traces.get(marker)
            if trace and trace["n"]:
                out[k, i] = trace["mean"]
    return out


def _cluster_rows(result, spec, marks, unit):
    """The time_tests and time_clusters rows of one family (`result` of cluster_test, its members the spec's markers). `marks` says which test it is."""
    tests, clusters = [], []
    for k, marker in enumerate(spec.markers):
        size = result["sizes"][k]
        n_a, n_b = (size[0], size[1]) if isinstance(size, list) else (size, None)
        if not (n_a or n_b):
            continue
        own = []
        for c in result["clusters"]:
            if c["member"] != k:
                continue
            row = {**marks, "marker": marker, "unit_kind": unit, "start_s": c["start_s"], "end_s": c["end_s"], "sign": c["sign"], "mass": c["mass"], "p": c["p"],
                   "significant": bool(c["p"] < spec.alpha)}
            own.append(row)
        clusters += own
        found = [r for r in own if r["significant"]]
        tested = result["tested_members"][k]
        tests.append({**marks, "marker": marker, "procedure": CLUSTER, "unit_kind": unit, "n_a": n_a, "n_b": n_b,
                      "n_arrangements": result["n_arrangements"] if tested else 0, "p_smallest": result["p_smallest"][k],
                      "n_periods": len(found), "periods": periods_text(found)})
    return tests, clusters


def tested_times(spec, grid):
    """Which points of the trials' time axis are tested: those outside the baseline window, or all of them where the baseline is a region of each recording."""
    return np.ones(len(grid), dtype=bool) if spec.region_baseline else outside(grid, *spec.baseline)


def response_tests(spec, traces, grid, parts=()):
    """
    The response tests of one set of recordings (a whole group without factors, or one cell of a design).

    traces: {subject: {marker: {"n", "mean"}}}, each animal's trace over all its trials. grid: its time axis. parts: for a design, what run.py kept of each
    recording of the set ({"entry", "traces"}), so that an animal's sessions can be tested on their own.

    Returns {"time_tests", "time_clusters", "time_bands"}.
    """
    settings = settings_of(spec)
    tests, clusters, bands = [], [], []
    if not settings.on or grid is None:
        return {name: pd.DataFrame() for name in TIME_FRAMES}
    tested = tested_times(spec, grid)
    markers = list(spec.markers)
    subjects = list(dict.fromkeys(str(s["subject"]) for s in spec.subjects))
    traces = {str(name): value for name, value in traces.items()}
    families = []
    if len(subjects) >= 2:
        families.append((ALL_ANIMALS, "animal", [traces.get(name, {}) for name in subjects]))
    for name in subjects:
        sessions = [p["traces"] for p in sorted((p for p in parts if str(p["entry"]["subject"]) == name), key=lambda p: p["entry"].get("session", 0))]
        if len(sessions) >= 2:
            families.append((name, "session", sessions))

    consecutive = consecutive_of(spec)
    for subject, unit, units in families:
        members = _stack(units, markers, len(grid))
        marks = {"against": BASELINE, "stratum": "", "subject": subject, "level_a": "", "level_b": ""}
        if settings.cluster:
            result = cluster_test(members, grid, tested=tested, cluster_p=settings.cluster_p, permutations=settings.permutations, seed=settings.seed)
            more_tests, more_clusters = _cluster_rows(result, spec, marks, unit)
            tests += more_tests
            clusters += more_clusters
        if settings.bootstrap:
            for k, marker in enumerate(markers):
                own = members[k][np.isfinite(members[k]).all(axis=1)]
                if not len(own):
                    continue
                band = bootstrap_periods(own, grid, tested=tested, alpha=spec.alpha, resamples=settings.resamples, consecutive_s=consecutive,
                                         seed=settings.seed)
                tests.append({**marks, "marker": marker, "procedure": BOOTSTRAP, "unit_kind": unit, "n_a": len(own), "n_b": None,
                              "n_arrangements": settings.resamples if band else 0, "p_smallest": np.nan,
                              "n_periods": len(band["periods"]) if band else 0, "periods": periods_text(band["periods"]) if band else ""})
                if band:
                    bands.append(pd.DataFrame({"subject": subject, "marker": marker, "unit_kind": unit, "n": band["n"], "time": grid, "mean": band["mean"],
                                               "lower": band["lower"], "upper": band["upper"], "excludes_zero": band["excludes_zero"],
                                               "sustained": band["sustained"]}))
    return {"time_tests": _table(tests, TIME_TEST_COLUMNS), "time_clusters": _table(clusters, TIME_CLUSTER_COLUMNS),
            "time_bands": pd.concat(bands, ignore_index=True)[TIME_BAND_COLUMNS] if bands else pd.DataFrame()}


def _pairs_correction(tests, clusters, n_pairs, alpha):
    """With more than two levels: every p (and the smallest possible) times the number of pairs."""
    if n_pairs < 2:
        return
    for row in clusters:
        row["p"] = min(1.0, row["p"] * n_pairs)
        row["significant"] = bool(row["p"] < alpha)
    for row in tests:
        row["p_smallest"] = min(1.0, row["p_smallest"] * n_pairs) if np.isfinite(row["p_smallest"]) else row["p_smallest"]
        found = [c for c in clusters if c["significant"] and all(c[key] == row[key] for key in ("stratum", "subject", "marker", "level_a", "level_b"))]
        row["n_periods"], row["periods"] = len(found), periods_text(found)


def level_tests(results):
    """The level tests of a design that compares a factor, from the recordings' traces and the animals' level traces (results.session_traces and
    .comparison_traces): {"time_tests", "time_clusters"}."""
    spec = results.spec
    settings = settings_of(spec)
    grid = results.trace_grid
    recordings, animals = results.session_traces, results.comparison_traces
    tests, clusters = [], []
    if settings.cluster and spec.compare and grid is not None and recordings is not None and len(recordings):
        _factor, levels, _others, strata = sides(spec)
        recordings = with_sides(recordings, spec)
        markers = list(spec.markers)
        tested = tested_times(spec, grid)
        subjects = list(dict.fromkeys(str(s["subject"]) for s in spec.subjects))
        pairs = list(itertools.combinations(levels, 2))
        for stratum in strata:
            for a, b in pairs:
                marks = {"against": LEVEL, "stratum": stratum, "level_a": a, "level_b": b}
                here = recordings[(recordings["stratum"] == stratum) & recordings["level"].isin([a, b])]
                for subject in subjects:
                    own = here[here["subject"] == subject]
                    sessions = {key: g for key, g in own.groupby(["level", "session"], sort=True)}
                    keys = sorted(sessions, key=lambda key: (key[0] != a, key[1]))
                    first = np.array([key[0] == a for key in keys], bool)
                    if not (first.any() and (~first).any() and len(keys) >= 3):
                        continue
                    members = np.full((len(markers), len(keys), len(grid)), np.nan)
                    for i, key in enumerate(keys):
                        for marker, g in sessions[key].groupby("marker", sort=False):
                            members[markers.index(marker), i] = g.sort_values("time")["value"].to_numpy(float)
                    result = cluster_test(members, grid, groups=first, tested=tested, cluster_p=settings.cluster_p, permutations=settings.permutations,
                                          seed=settings.seed)
                    more_tests, more_clusters = _cluster_rows(result, spec, {**marks, "subject": subject}, "session")
                    tests += more_tests
                    clusters += more_clusters
                if animals is None or not len(animals):
                    continue
                levels_of = animals[(animals["stratum"] == stratum) & (animals["subject"] != ALL_ANIMALS) & animals["level"].isin([a, b])]
                traces = {key: g.sort_values("time")["value"].to_numpy(float)
                          for key, g in levels_of.groupby(["subject", "level", "marker"], sort=False)}
                both = [s for s in subjects if any((s, a, m) in traces and (s, b, m) in traces for m in markers)]
                if len(both) < 2:
                    continue
                differences = np.full((len(markers), len(both), len(grid)), np.nan)
                for i, subject in enumerate(both):
                    for k, marker in enumerate(markers):
                        if (subject, a, marker) in traces and (subject, b, marker) in traces:
                            differences[k, i] = traces[(subject, a, marker)] - traces[(subject, b, marker)]
                result = cluster_test(differences, grid, tested=tested, cluster_p=settings.cluster_p, permutations=settings.permutations, seed=settings.seed)
                more_tests, more_clusters = _cluster_rows(result, spec, {**marks, "subject": ALL_ANIMALS}, "animal")
                tests += more_tests
                clusters += more_clusters
        _pairs_correction(tests, clusters, len(pairs), spec.alpha)
    return {"time_tests": _table(tests, TIME_TEST_COLUMNS), "time_clusters": _table(clusters, TIME_CLUSTER_COLUMNS)}


def add_level_tests(results):
    """level_tests put after the response tests in results.time_tests and .time_clusters."""
    for name, table in level_tests(results).items():
        have = getattr(results, name)
        if len(table):
            setattr(results, name, pd.concat([have, table], ignore_index=True) if have is not None and len(have) else table)


def _units(row):
    n_a = int(row["n_a"])
    if row["unit_kind"] == "animal":
        return f"{'a difference of levels' if row['against'] == LEVEL else 'a response'} across {n_a} animals"
    if row["against"] == LEVEL:
        return f"{n_a} against {int(row['n_b'])} sessions of one animal"
    return f"a response over {n_a} sessions"


def time_notes(results):
    """What the time-resolved tests of a result could not do, each said once."""
    spec = results.spec
    tests = results.time_tests
    if tests is None or not len(tests):
        return []
    notes = []
    cluster = tests[tests["procedure"] == CLUSTER]
    stuck, untested = {}, {}
    for _index, row in cluster.iterrows():
        smallest = float(row["p_smallest"])
        if not np.isfinite(smallest):
            untested[_units(row)] = None
        elif smallest >= spec.alpha:
            stuck[(_units(row), smallest)] = None
    if stuck:
        notes.append({"level": "info", "measure": "",
                      "text": f"Time-resolved: these cluster tests cannot reach p < {spec.alpha:g}, however large the difference: "
                              + "; ".join(f"{what} (smallest p {smallest:.3g})" for what, smallest in stuck) + "."})
    if untested:
        notes.append({"level": "info", "measure": "", "text": "Time-resolved: too few units for a cluster test: " + "; ".join(untested) + "."})
    short = tests[(tests["procedure"] == BOOTSTRAP) & (tests["n_arrangements"] == 0)]
    if len(short):
        what = list(dict.fromkeys(_units(row) for _index, row in short.iterrows()))
        notes.append({"level": "info", "measure": "",
                      "text": f"Time-resolved: no bootstrap interval from fewer than {least_units(spec.alpha)} units (with fewer it excludes zero by chance "
                              f"more often than {spec.alpha:g}): " + "; ".join(what) + "."})
    return notes
