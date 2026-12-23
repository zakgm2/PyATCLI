"""
analysis/group/compare.py
-------------------------
Comparing the levels of one factor of a design (sucrose with extinction, say), and the sessions of a cell with each other, on the numbers a group analysis
made: the mean of each measure over the valid trials of every recording (stats.session_means).

The levels of the factor GroupSpec.compare names are compared within each combination of the other factors (a stratum: "mPFC", or "(all)" when there is no
other factor), for every pair of levels, every marker and every measure, in ways that answer different questions:

  within each animal (comparisons_within)   does this animal differ between the two levels? Its recordings are the observations, each worth its session mean.
                                            A two-sided permutation test on the difference of the two means, exact: every way of dealing the sessions into the
                                            two levels (random ways above EXACT_LIMIT). With 4 sessions against 4 there are 70 ways, so p cannot go below
                                            2/70 = 0.029, and gets there only if the two sets of sessions do not overlap. Hedges' g is the effect size.
                                            It says nothing about other animals, and takes the sessions to be exchangeable: if one level was always recorded
                                            after the other, a drift over days is not told apart from the level.
  across animals (comparisons_across)       do animals differ between the levels? Animals are the observations, each worth the mean of its session means in a
                                            level: a paired t-test, an exact sign-flip permutation test (p cannot go below 2/2^n with n animals) and Cohen's dz;
                                            and the trial-level mixed model (stats.analyse_measure with the levels in the place of the markers: random
                                            intercepts for subject and subject x level, subject-based degrees of freedom).
  repeated-measures ANOVA (anova)           level x marker (level alone with one marker), both within animals, on each animal's mean per level; the
                                            Greenhouse-Geisser corrected p beside the plain one; the animals that have every combination.

Sessions, within a cell (wherever an animal has two or more there):

  session_trends    the slope of the session means on the session number: per animal (3 sessions or more; a permutation test over the orders) and across
                    animals (a one-sample t-test on their slopes)
  session_pairs     one session against another across animals (paired t-test), corrected over the pairs

p values are corrected (GroupSpec.correction) within a family: an animal (or the animals together), a stratum and a measure, over markers and pairs of levels;
for session pairs, a cell, a marker and a measure. Measures are never corrected for each other.
"""

import itertools
import math

import numpy as np
import pandas as pd
import scipy.stats as st
from statsmodels.stats.multitest import multipletests

from . import CORRECTION_LABELS, METRIC_LABELS
from .design import cell_label, factor_levels, factor_names, is_designed
from .stats import analyse_measure

ALL = "(all)"                       # the stratum of a design whose only factor is the one compared
ALL_ANIMALS = "(all animals)"       # the row of a session trend that is about the animals together
EXACT_LIMIT = 200_000               # arrangements; above it random ones are drawn instead
RANDOM_PERMUTATIONS = 99_999

COMPARISON_FRAMES = ("comparisons_within", "comparisons_across", "anova", "session_trends", "session_pairs")

WITHIN_COLUMNS = ["factor", "stratum", "subject", "marker", "measure", "level_a", "level_b", "n_a", "n_b", "mean_a", "mean_b", "difference", "hedges_g",
                  "p", "p_adjusted", "significant", "p_smallest", "test", "n_permutations"]
ACROSS_COLUMNS = ["factor", "stratum", "marker", "measure", "level_a", "level_b", "n_subjects", "mean_a", "mean_b", "difference", "ci_low", "ci_high", "t",
                  "df", "p_t", "p_t_adjusted", "p_permutation", "p_permutation_adjusted", "p_smallest", "dz", "p_model", "p_model_adjusted"]
ANOVA_COLUMNS = ["factor", "stratum", "measure", "effect", "n_subjects", "df_effect", "df_error", "F", "p", "epsilon_gg", "p_gg", "partial_eta_sq"]
TREND_COLUMNS = ["subject", "marker", "measure", "n", "slope", "ci_low", "ci_high", "t", "df", "p", "p_smallest", "test"]
PAIR_COLUMNS = ["marker", "measure", "session_a", "session_b", "n_subjects", "mean_a", "mean_b", "difference", "ci_low", "ci_high", "t", "df", "p",
                "p_adjusted", "significant"]
# (with factors, both session tables begin with "cell" and a column per factor, like the other tables of a design)

_NAN = float("nan")


# ---- the tests -----------------------------------------------------------------------------------
def smallest_p(n_a, n_b):
    """The smallest two-sided p a permutation test of n_a values against n_b can give."""
    total = math.comb(n_a + n_b, n_a)
    if total > EXACT_LIMIT:
        return 1.0 / (RANDOM_PERMUTATIONS + 1)
    return min(1.0, (2.0 if n_a == n_b else 1.0) / total)


def smallest_sign_p(n):
    """The smallest two-sided p a sign-flip test of n paired differences can give."""
    if n < 1:
        return _NAN
    if 2 ** n > EXACT_LIMIT:
        return 1.0 / (RANDOM_PERMUTATIONS + 1)
    return min(1.0, 2.0 / 2 ** n)


def _least(observed, spread):
    """What an arrangement has to reach to count as at least as far out as the one observed (rounding must not drop the observed one itself)."""
    return observed - 1e-9 * max(observed, spread, 1e-300)


def _chunks(total, size=20_000):
    while total > 0:
        yield min(size, total)
        total -= size


def permutation_test(a, b, seed=0):
    """Two-sided permutation test on the difference of the means of a and b: {"p", "n_permutations", "test"}."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    values = np.concatenate([a, b])
    n_a, n = len(a), len(values)
    observed = abs(a.mean() - b.mean())
    least = _least(observed, float(np.ptp(values)))
    whole = values.sum()

    def as_far(sums):
        return np.abs(sums / n_a - (whole - sums) / (n - n_a)) >= least

    total = math.comb(n, n_a)
    if total <= EXACT_LIMIT:
        chosen = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n), n_a)), np.intp, total * n_a).reshape(total, n_a)
        return {"p": float(as_far(values[chosen].sum(axis=1)).mean()), "n_permutations": total, "test": "exact permutation"}
    rng = np.random.default_rng(seed)
    count = 0
    for size in _chunks(RANDOM_PERMUTATIONS):
        count += int(as_far(rng.permuted(np.tile(values, (size, 1)), axis=1)[:, :n_a].sum(axis=1)).sum())
    return {"p": (count + 1) / (RANDOM_PERMUTATIONS + 1), "n_permutations": RANDOM_PERMUTATIONS, "test": "random permutations"}


def sign_flip_test(differences, seed=0):
    """Two-sided p of the mean of paired differences against zero, over every way of flipping their signs (random ways above EXACT_LIMIT)."""
    d = np.asarray(differences, float)
    n = len(d)
    least = _least(abs(d.mean()), float(np.abs(d).max()))
    if 2 ** n <= EXACT_LIMIT:
        signs = 1.0 - 2.0 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
        return float((np.abs(signs @ d) / n >= least).mean())
    rng = np.random.default_rng(seed)
    count = 0
    for size in _chunks(RANDOM_PERMUTATIONS):
        count += int((np.abs((rng.integers(0, 2, (size, n)) * 2.0 - 1.0) @ d) / n >= least).sum())
    return (count + 1) / (RANDOM_PERMUTATIONS + 1)


def trend_test(sessions, values, seed=0):
    """The slope of `values` on the session numbers, and its two-sided permutation p over the orders the values could have come in:
    {"slope", "p", "p_smallest", "test"}."""
    s, v = np.asarray(sessions, float), np.asarray(values, float)
    c = s - s.mean()
    scale = float(c @ c)
    slope = float(c @ v / scale)
    least = _least(abs(slope), float(np.ptp(v)) / max(float(np.ptp(s)), 1.0))
    n = len(v)
    total = math.factorial(n)
    if total <= EXACT_LIMIT:
        orders = np.fromiter(itertools.chain.from_iterable(itertools.permutations(range(n))), np.intp, total * n).reshape(total, n)
        mirrored = np.allclose(np.sort(c), np.sort(-c))               # the reversed order is then as far out the other way
        return {"slope": slope, "p": float((np.abs(v[orders] @ c / scale) >= least).mean()), "p_smallest": min(1.0, (2.0 if mirrored else 1.0) / total),
                "test": "exact permutation"}
    rng = np.random.default_rng(seed)
    count = 0
    for size in _chunks(RANDOM_PERMUTATIONS):
        count += int((np.abs(rng.permuted(np.tile(v, (size, 1)), axis=1) @ c / scale) >= least).sum())
    return {"slope": slope, "p": (count + 1) / (RANDOM_PERMUTATIONS + 1), "p_smallest": 1.0 / (RANDOM_PERMUTATIONS + 1), "test": "random permutations"}


def hedges_g(a, b):
    """The difference of the means of a and b in pooled standard deviations, with the small-sample correction (NaN with fewer than 2 in either)."""
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return _NAN
    pooled = math.sqrt(((n_a - 1) * np.var(a, ddof=1) + (n_b - 1) * np.var(b, ddof=1)) / (n_a + n_b - 2))
    if not pooled > 0:
        return _NAN
    return float((np.mean(a) - np.mean(b)) / pooled * (1 - 3 / (4 * (n_a + n_b) - 9)))


def _paired(a, b):
    """a against b in the same animals: the means, the difference a - b with its 95% interval, the paired t-test and Cohen's dz."""
    d = a - b
    n = len(d)
    out = {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "difference": float(d.mean()), "ci_low": _NAN, "ci_high": _NAN, "t": _NAN, "df": _NAN,
           "p_t": _NAN, "dz": _NAN}
    if n < 2:
        return out
    out["df"] = float(n - 1)
    sd = float(d.std(ddof=1))
    if sd > 0:
        se = sd / math.sqrt(n)
        t = out["difference"] / se
        half = float(st.t.ppf(0.975, n - 1)) * se
        out.update(t=float(t), p_t=float(2 * st.t.sf(abs(t), n - 1)), ci_low=out["difference"] - half, ci_high=out["difference"] + half,
                   dz=out["difference"] / sd)
    return out


def _contrasts(k):
    """k - 1 orthonormal contrasts between k levels, as columns."""
    q, _r = np.linalg.qr(np.column_stack([np.ones(k), np.eye(k)[:, :k - 1]]))
    return q[:, 1:]


def rm_anova(values, names):
    """
    Repeated-measures ANOVA of a complete table: animals x the levels of one within-animal factor, or animals x levels x levels of two; `names` are the
    factors'. Each effect is tested against its own animal x effect term, and also with its degrees of freedom shrunk by the Greenhouse-Geisser epsilon.
    Returns one dict per effect: effect, n_subjects, df_effect, df_error, F, p, epsilon_gg, p_gg, partial_eta_sq.
    """
    values = np.asarray(values, float)
    n, shape = values.shape[0], values.shape[1:]
    cells = values.reshape(n, -1)
    if len(shape) == 1:
        effects = [(names[0], _contrasts(shape[0]))]
    else:
        a, b = shape
        level_a, level_b = np.full((a, 1), 1 / math.sqrt(a)), np.full((b, 1), 1 / math.sqrt(b))
        effects = [(names[0], np.kron(_contrasts(a), level_b)), (names[1], np.kron(level_a, _contrasts(b))),
                   (f"{names[0]} x {names[1]}", np.kron(_contrasts(a), _contrasts(b)))]
    out = []
    for effect, contrasts in effects:
        scores = cells @ contrasts
        df = scores.shape[1]
        centre = scores.mean(axis=0)
        residual = scores - centre
        ss_effect = n * float(centre @ centre)
        ss_error = float((residual ** 2).sum())
        df_error = df * (n - 1)
        row = {"effect": effect, "n_subjects": n, "df_effect": df, "df_error": df_error, "F": _NAN, "p": _NAN, "epsilon_gg": _NAN, "p_gg": _NAN,
               "partial_eta_sq": _NAN}
        if n >= 2 and ss_error > 1e-20 * max(ss_effect, float((cells ** 2).sum()), 1e-300):
            f = (ss_effect / df) / (ss_error / df_error)
            spread = residual.T @ residual / (n - 1)
            epsilon = float(np.trace(spread) ** 2 / (df * np.trace(spread @ spread)))
            epsilon = min(1.0, max(1.0 / df, epsilon))
            row.update(F=float(f), p=float(st.f.sf(f, df, df_error)), epsilon_gg=epsilon, p_gg=float(st.f.sf(f, df * epsilon, df_error * epsilon)),
                       partial_eta_sq=ss_effect / (ss_effect + ss_error))
        out.append(row)
    return out


def _adjust(rows, family, source, target, spec, flag=None):
    """rows[target] = rows[source] corrected for multiple comparisons within each family (the values of the `family` keys)."""
    groups = {}
    for row in rows:
        row[target] = _NAN
        groups.setdefault(tuple(row.get(k) for k in family), []).append(row)
    for members in groups.values():
        found = [r for r in members if np.isfinite(r.get(source, _NAN))]
        if found:
            adjusted = multipletests([r[source] for r in found], alpha=spec.alpha, method=spec.correction)[1]
            for r, value in zip(found, adjusted):
                r[target] = float(value)
    if flag:
        for row in rows:
            row[flag] = bool(np.isfinite(row[target]) and row[target] < spec.alpha)


# ---- the design ----------------------------------------------------------------------------------
def sides(spec):
    """What comparing spec.compare is about: the factor, its levels, the other factors, and the strata (their combinations, ALL without any)."""
    factor = spec.compare
    levels = [str(v) for v in factor_levels(spec.subjects)[factor]]
    others = [f for f in factor_names(spec.subjects) if f != factor]
    strata = list(dict.fromkeys(cell_label(s, others) or ALL for s in spec.subjects))
    return factor, levels, others, strata


def comparison_plan(entries, compare):
    """
    What comparing the levels of the factor `compare` would test, worked out from the design alone (as if every recording had usable trials):

        within  [{"subject", "stratum", "level_a", "level_b", "n_a", "n_b", "p_smallest"}]   each animal's sessions on both sides, and the smallest p they can give
        across  [{"stratum", "level_a", "level_b", "n_subjects", "p_smallest"}]              the animals that have both sides, and the smallest sign-flip p
                                                                                             (None with fewer than 2)
        missing ["Rat2 (mPFC) has no recording under extinction: it is not compared there."]

    All empty if `compare` is not a factor of the entries with two levels or more.
    """
    out = {"within": [], "across": [], "missing": []}
    levels = [str(v) for v in factor_levels(entries).get(compare, [])]
    if len(levels) < 2:
        return out
    others = [f for f in factor_names(entries) if f != compare]
    counts = {}
    for e in entries:
        key = (cell_label(e, others) or ALL, str(e.get("subject")), str((e.get("factors") or {}).get(compare)))
        counts[key] = counts.get(key, 0) + 1
    strata = list(dict.fromkeys(k[0] for k in counts))
    subjects = list(dict.fromkeys(str(e.get("subject")) for e in entries))
    for stratum in strata:
        where = "" if stratum == ALL else f" ({stratum})"
        here = [s for s in subjects if any((stratum, s, level) in counts for level in levels)]
        for subject in here:
            gone = [level for level in levels if (stratum, subject, level) not in counts]
            if gone:
                out["missing"].append(f"{subject}{where} has no recording under {' or '.join(gone)}: it is not compared there.")
        for a, b in itertools.combinations(levels, 2):
            both = 0
            for subject in here:
                n_a, n_b = counts.get((stratum, subject, a), 0), counts.get((stratum, subject, b), 0)
                if n_a and n_b:
                    both += 1
                    out["within"].append({"subject": subject, "stratum": stratum, "level_a": a, "level_b": b, "n_a": n_a, "n_b": n_b,
                                          "p_smallest": smallest_p(n_a, n_b)})
            out["across"].append({"stratum": stratum, "level_a": a, "level_b": b, "n_subjects": both, "p_smallest": smallest_sign_p(both) if both >= 2 else None})
    return out


def with_sides(table, spec):
    """A table with a column per factor (a design's session means, say) with the level of the compared factor and the stratum of every row."""
    factor, _levels, others, _strata = sides(spec)
    table = table.copy()
    table["subject"] = table["subject"].astype(str)
    table["level"] = table[factor].astype(str)
    table["stratum"] = table[others].astype(str).agg(", ".join, axis=1) if others else ALL
    return table


def _within(table, spec, notes):
    factor, levels, _others, strata = sides(spec)
    subjects = list(dict.fromkeys(str(s["subject"]) for s in spec.subjects))
    rows = []
    for measure in spec.metrics:
        for stratum in strata:
            for subject in subjects:
                own = table[(table["measure"] == measure) & (table["stratum"] == stratum) & (table["subject"] == subject)]
                for marker in spec.markers:
                    here = own[own["marker"] == marker]
                    for a, b in itertools.combinations(levels, 2):
                        va = here.loc[here["level"] == a, "mean"].to_numpy(float)
                        vb = here.loc[here["level"] == b, "mean"].to_numpy(float)
                        if not len(va) or not len(vb):
                            continue
                        rows.append({"factor": factor, "stratum": stratum, "subject": subject, "marker": marker, "measure": measure, "level_a": a,
                                     "level_b": b, "n_a": len(va), "n_b": len(vb), "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                                     "difference": float(va.mean() - vb.mean()), "hedges_g": hedges_g(va, vb), "p_smallest": smallest_p(len(va), len(vb)),
                                     **permutation_test(va, vb)})
    _adjust(rows, ("subject", "stratum", "measure"), "p", "p_adjusted", spec, flag="significant")
    _say_what_cannot_pass(rows, spec, notes)
    return rows


def _say_what_cannot_pass(rows, spec, notes):
    """Warnings for within-animal comparisons that no data could make significant: too few sessions, or too many comparisons corrected together."""
    said = set()
    for r in rows:
        key = (r["subject"], r["stratum"], r["level_a"], r["level_b"], r["n_a"], r["n_b"])
        where = "" if r["stratum"] == ALL else f", {r['stratum']}"
        if r["p_smallest"] >= spec.alpha and key not in said:
            said.add(key)
            notes.append({"level": "warning", "measure": "",
                          "text": f"{r['subject']}{where}: with {r['n_a']} session{'s' if r['n_a'] != 1 else ''} of {r['level_a']} and {r['n_b']} of "
                                  f"{r['level_b']}, p cannot go below "
                                  f"{r['p_smallest']:.3g}, so this comparison cannot reach {spec.alpha:g} whatever the data."})
    if spec.correction not in ("holm", "bonferroni"):
        return
    families = {}
    for r in rows:
        families.setdefault((r["subject"], r["stratum"], r["measure"]), []).append(r["p_smallest"])
    stuck = {len(p) for p in families.values() if len(p) > 1 and min(p) < spec.alpha <= min(p) * len(p)}
    if stuck:
        n = max(stuck)
        least = min(min(p) * len(p) for p in families.values() if len(p) == n)
        notes.append({"level": "warning", "measure": "",
                      "text": f"{CORRECTION_LABELS.get(spec.correction, spec.correction)} corrects {n} comparisons together within an animal (markers x pairs of "
                              f"{spec.compare}), so the smallest corrected p is {least:.3g}: none can pass {spec.alpha:g}. Comparing fewer markers (the one the "
                              "question is about, chosen beforehand) avoids this."})


def _across(table, results, notes):
    spec = results.spec
    factor, levels, others, strata = sides(spec)
    subjects = list(dict.fromkeys(str(s["subject"]) for s in spec.subjects))
    trials = results.trials
    valid = trials[trials["valid"].astype(bool)] if len(trials) else trials
    if len(valid):
        level = valid[factor].astype(str)
        where = valid[others].astype(str).agg(", ".join, axis=1) if others else pd.Series(ALL, index=valid.index)
        valid = valid.assign(_level=level, _stratum=where, subject=valid["subject"].astype(str))
    rows, effects, unfitted = [], [], []
    for measure in spec.metrics:
        for stratum in strata:
            here = table[(table["measure"] == measure) & (table["stratum"] == stratum)]
            if not len(here):
                continue
            means = here.groupby(["subject", "level", "marker"], sort=False)["mean"].mean()          # an animal's sessions in a level, each counting once
            have = set(means.index)
            for marker in spec.markers:
                own = valid[(valid["_stratum"] == stratum) & (valid["marker"] == marker) & valid[measure].notna()] if len(valid) else valid
                model = {}
                if len(own):
                    d = pd.DataFrame({"y": own[measure].to_numpy(float), "subject": own["subject"].to_numpy(), "marker": own["_level"].to_numpy()})
                    if sum(d.loc[d["marker"] == level, "subject"].nunique() >= 2 for level in levels) >= 2:
                        fit = analyse_measure(d, measure, levels, "trials", spec.correction, spec.alpha)
                        if fit["model"]["status"] == "fitted":
                            model = {(r["marker_a"], r["marker_b"]): r["p_t"] for r in fit["pairwise"]}
                        else:
                            unfitted.append(f"{METRIC_LABELS[measure]}, {marker}" + ("" if stratum == ALL else f", {stratum}"))
                for a, b in itertools.combinations(levels, 2):
                    paired = [s for s in subjects if (s, a, marker) in have and (s, b, marker) in have]
                    if not paired:
                        continue
                    va = np.array([means[(s, a, marker)] for s in paired], float)
                    vb = np.array([means[(s, b, marker)] for s in paired], float)
                    enough = len(paired) >= 2
                    rows.append({"factor": factor, "stratum": stratum, "marker": marker, "measure": measure, "level_a": a, "level_b": b,
                                 "n_subjects": len(paired), **_paired(va, vb), "p_permutation": sign_flip_test(va - vb) if enough else _NAN,
                                 "p_smallest": smallest_sign_p(len(paired)) if enough else _NAN, "p_model": model.get((a, b), _NAN)})
            present = [level for level in levels if (here["level"] == level).any()]
            markers = [m for m in spec.markers if (here["marker"] == m).any()]
            complete = [s for s in subjects if all((s, level, m) in have for level in present for m in markers)]
            if len(present) >= 2 and markers and len(complete) >= 2:
                cube = np.array([[[means[(s, level, m)] for m in markers] for level in present] for s in complete], float)
                found = rm_anova(cube[:, :, 0], [factor]) if len(markers) == 1 else rm_anova(cube, [factor, "marker"])
                effects.extend({"factor": factor, "stratum": stratum, "measure": measure, **r} for r in found)
    for source, target in (("p_t", "p_t_adjusted"), ("p_permutation", "p_permutation_adjusted"), ("p_model", "p_model_adjusted")):
        _adjust(rows, ("stratum", "measure"), source, target, spec)
    if unfitted:
        notes.append({"level": "info", "measure": "", "text": f"The mixed model comparing {factor} could not be fitted for: " + "; ".join(dict.fromkeys(unfitted))
                      + ". The tests on each animal's means do not depend on it."})
    few = [r for r in rows if r["n_subjects"] < 2 or r["p_smallest"] >= spec.alpha]
    if few:
        n = max(r["n_subjects"] for r in few)
        floor = f" (a sign-flip test cannot go below p = {smallest_sign_p(n):.3g} with {n})" if n >= 2 else ""
        notes.append({"level": "warning", "measure": "", "text": f"The tests across animals have very little power where {n} or fewer animals have both sides of "
                                                                f"a comparison{floor}. Treat those results as pilot numbers."})
    return rows, effects


def _sessions(results):
    spec = results.spec
    table = results.session_means
    factors = factor_names(spec.subjects)
    cells = {}
    for s in spec.subjects:
        cells.setdefault(cell_label(s, factors) if factors else None, {f: s["factors"][f] for f in factors})
    subjects = list(dict.fromkeys(str(s["subject"]) for s in spec.subjects))
    table = table.assign(subject=table["subject"].astype(str))
    trends, pairs = [], []
    for measure in spec.metrics:
        for cell, levels in cells.items():
            marks = {} if cell is None else {"cell": cell, **levels}
            for marker in spec.markers:
                here = table[(table["measure"] == measure) & (table["marker"] == marker)]
                if cell is not None:
                    here = here[here["cell"].astype(str) == cell]
                slopes = []
                for subject in subjects:
                    own = here[here["subject"] == subject].sort_values("session")
                    if len(own) < 2:
                        continue
                    found = trend_test(own["session"].to_numpy(float), own["mean"].to_numpy(float))
                    slopes.append(found["slope"])
                    if len(own) >= 3:
                        trends.append({**marks, "subject": subject, "marker": marker, "measure": measure, "n": len(own), "ci_low": _NAN, "ci_high": _NAN,
                                       "t": _NAN, "df": _NAN, **found})
                if len(slopes) >= 2:
                    s = np.array(slopes, float)
                    one = _paired(s, np.zeros(len(s)))
                    trends.append({**marks, "subject": ALL_ANIMALS, "marker": marker, "measure": measure, "n": len(s), "slope": one["difference"],
                                   "ci_low": one["ci_low"], "ci_high": one["ci_high"], "t": one["t"], "df": one["df"], "p": one["p_t"], "p_smallest": _NAN,
                                   "test": "one-sample t on the animals' slopes"})
                if not len(here):
                    continue
                wide = here.pivot_table(index="subject", columns="session", values="mean", sort=False)
                for i, j in itertools.combinations(sorted(wide.columns), 2):
                    both = wide[[i, j]].dropna()
                    if len(both) < 2:
                        continue
                    one = _paired(both[i].to_numpy(float), both[j].to_numpy(float))
                    one.pop("dz")
                    one["p"] = one.pop("p_t")
                    pairs.append({**marks, "marker": marker, "measure": measure, "session_a": int(i), "session_b": int(j), "n_subjects": len(both), **one})
    _adjust(pairs, ("cell", "marker", "measure"), "p", "p_adjusted", spec, flag="significant")
    return trends, pairs


def _frame(rows, columns, marks=()):
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=[*marks, *columns])


def add_comparisons(results):
    """Adds to a design's GroupResults the comparisons of the levels of spec.compare and of the sessions, and notes saying what they can and cannot show.
    A group without a design is left as it was. Returns the results."""
    spec = results.spec
    means = results.session_means
    if not is_designed(spec.subjects) or means is None or not len(means):
        return results
    notes = []
    if spec.compare:
        table = with_sides(results.session_means, spec)
        notes.append({"level": "info", "measure": "",
                      "text": f"Comparing {spec.compare} within each animal takes its recordings as the observations: the p values say whether that animal's "
                              "sessions differ between the levels, not whether other animals' would. The sessions are taken to be exchangeable: if one level "
                              f"was always recorded before the other, a change over days (bleaching, expression, habituation) cannot be told apart from "
                              f"{spec.compare}."})
        within = _within(table, spec, notes)
        across, effects = _across(table, results, notes)
        if len(spec.metrics) > 1:
            notes.append({"level": "info", "measure": "", "text": "Each measure is corrected on its own; measures are not corrected for each other. Name the "
                                                                 "measure the question is about beforehand."})
        for subject_note in comparison_plan(spec.subjects, spec.compare)["missing"]:
            notes.append({"level": "warning", "measure": "", "text": subject_note})
        results.comparisons_within = _frame(within, WITHIN_COLUMNS)
        results.comparisons_across = _frame(across, ACROSS_COLUMNS)
        results.anova = _frame(effects, ANOVA_COLUMNS)
    trends, pairs = _sessions(results)
    factors = factor_names(spec.subjects)
    marks = ["cell", *factors] if factors else []
    results.session_trends = _frame(trends, TREND_COLUMNS, marks)
    results.session_pairs = _frame(pairs, PAIR_COLUMNS, marks)
    results.notes.extend(notes)
    return results
