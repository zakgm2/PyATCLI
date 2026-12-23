"""
analysis/timewise.py
--------------------
Where in time traces differ from zero (a response from its baseline), or two sets of traces from each other: cluster-based permutation tests and bootstrap
intervals of the mean. Event PETH uses it on a recording's trials, group analysis on animals and sessions. No plotting; float64 throughout.

Cluster-based permutation (Maris & Oostenveld 2007)
    At every time point tested a t statistic is computed. Neighbouring points whose t passes the point-wise threshold (two-sided, cluster_p) on the same side
    make a cluster; its mass is the sum of |t| over it. The units are then rearranged many times, and a cluster's p is the share of the arrangements whose
    largest cluster mass (over every time point tested and every member of the family: markers, say) is at least as large. That keeps the chance of any false
    cluster, anywhere in the family, below the p it is compared with. It says that a cluster's stretch of time differs, not at which instant it begins.

        against zero (and paired differences)   the arrangements flip the signs of whole units, all members together: with nothing there, a unit's trace is
                                                taken to be as likely upside down
        two groups                              the arrangements deal the units into the two groups again: with nothing there, they are taken to be
                                                exchangeable

    Every arrangement is tried when there are no more than `permutations` of them (exact); otherwise that many random ones, p = (count + 1) / (B + 1). With few
    units p cannot go below a floor ("p_smallest": 2 / 2^n against zero, 2/70 for 4 against 4), however large the effect.

Bootstrap interval (as Jean-Richard-dit-Bressel, Clifford & McNally 2020 describe it for photometry)
    Units are drawn with replacement `resamples` times and the percentile interval of their mean is taken at every time point, with the tails moved out for
    small samples (the expanded percentile interval, Hesterberg 2015). A period counts where the interval stays on one side of zero for at least
    `consecutive_s` seconds (their consecutive-threshold rule, the length of the low-pass filter's window): a single point says little. Beyond that rule there
    is no correction over time. A percentile interval lies within the range of its units, so when all n of them fall on one side of zero (with nothing there, a
    chance of 2^(1-n)) it must exclude zero: no interval is given for fewer units than make that chance alpha or less (6 at 0.05).
"""

import itertools
import math
from dataclasses import dataclass, fields

import numpy as np
import scipy.stats as st

CLUSTER_P = 0.05
PERMUTATIONS = 10_000
RESAMPLES = 5_000
LEAST_PERMUTATIONS = 100
LEAST_RESAMPLES = 1_000
_CHUNK_VALUES = 1_000_000                     # arrangements x time points x members worked on at once


@dataclass(frozen=True)
class TimeTests:
    """Which time-resolved tests to make, and how. consecutive_s None: the longer of the smoothing window and one period of the low-pass filter
    (auto_consecutive_s)."""

    cluster: bool = False
    bootstrap: bool = False
    cluster_p: float = CLUSTER_P
    permutations: int = PERMUTATIONS
    resamples: int = RESAMPLES
    consecutive_s: float | None = None
    seed: int = 0

    @property
    def on(self):
        return bool(self.cluster or self.bootstrap)

    def problems(self):
        """What makes these settings unusable, as plain sentences (empty = fine)."""
        out = []
        for name in ("cluster", "bootstrap"):
            if not isinstance(getattr(self, name), bool):
                out.append(f"Time tests: {name} must be true or false.")
        if not (_number(self.cluster_p) and 0 < self.cluster_p < 1):
            out.append("Time tests: the cluster-forming threshold must be a p between 0 and 1.")
        if not (_whole(self.permutations) and self.permutations >= LEAST_PERMUTATIONS):
            out.append(f"Time tests: permutations must be a whole number of at least {LEAST_PERMUTATIONS:,}.")
        if not (_whole(self.resamples) and self.resamples >= LEAST_RESAMPLES):
            out.append(f"Time tests: bootstrap resamples must be a whole number of at least {LEAST_RESAMPLES:,}.")
        if not (self.consecutive_s is None or (_number(self.consecutive_s) and self.consecutive_s >= 0)):
            out.append("Time tests: the consecutive threshold must be zero or a positive number of seconds.")
        if not (_whole(self.seed) and self.seed >= 0):
            out.append("Time tests: the seed must be a whole number, zero or more.")
        return out

    def to_dict(self):
        """Only what is not the default ({}: no test)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != f.default}

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown time test setting(s): {', '.join(unknown)}")
        return cls(**d)


def _number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(v)


def _whole(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def auto_consecutive_s(smooth_s=0.0, cutoff_hz=None):
    """The consecutive threshold taken when none is given: the longer of the moving-average window the traces were smoothed with and one period of the low-pass
    cutoff, in seconds."""
    return max(float(smooth_s or 0.0), 1.0 / float(cutoff_hz) if cutoff_hz else 0.0)


def outside(time, start, end):
    """True for the times that are not in the window start..end (a baseline window: the traces were made zero there, so it is not tested)."""
    time = np.asarray(time, dtype=np.float64)
    return (time < start - 1e-9) | (time > end + 1e-9)


def _runs(sign):
    """[(first, last, sign)] of every stretch of one non-zero value."""
    sign = np.asarray(sign)
    if not len(sign):
        return []
    edges = np.flatnonzero(np.diff(sign) != 0) + 1
    starts, ends = np.r_[0, edges], np.r_[edges, len(sign)] - 1
    return [(int(a), int(b), int(sign[a])) for a, b in zip(starts, ends) if sign[a] != 0]


def _largest_run(values):
    """For every row of a matrix of values >= 0: the largest sum of a stretch of non-zero ones."""
    total = np.cumsum(values, axis=1)
    before = np.maximum.accumulate(np.where(values == 0, total, 0.0), axis=1)      # the sum up to the last zero
    return (total - before).max(axis=1)


# ---- cluster-based permutation -------------------------------------------------------------------
def _against_zero(values, present):
    """(t(signs), degrees of freedom) for one member: values is units x time, zero for the units it does not have; signs is arrangements x units."""
    n = int(present.sum())
    squares = (values ** 2).sum(axis=0)

    def t(signs):
        mean = signs @ values / n
        variance = (squares - n * mean ** 2) / (n - 1)
        flat = variance <= 1e-12 * squares / n                       # no spread left (or rounding noise): no statistic
        with np.errstate(divide="ignore", invalid="ignore"):
            out = mean / np.sqrt(np.where(flat, 1.0, variance) / n)
        out[flat] = 0.0
        return out

    return t, n - 1


def _between(values, present):
    """(t(first), degrees of freedom) for one member: first is arrangements x units, 1 where a unit is dealt into the first group."""
    n = int(present.sum())
    values = np.where(present[:, None], values - values[present].mean(axis=0), 0.0)        # (t does not move with a shift; this keeps the sums small)
    squares = values ** 2
    total, total_squares = values.sum(axis=0), squares.sum(axis=0)
    here = present.astype(np.float64)

    def t(first):
        n_a = first @ here
        n_b = n - n_a
        usable = (n_a >= 1) & (n_b >= 1)
        n_a, n_b = np.where(usable, n_a, 1.0)[:, None], np.where(usable, n_b, 1.0)[:, None]
        sum_a, squares_a = first @ values, first @ squares
        mean_a, mean_b = sum_a / n_a, (total - sum_a) / n_b
        within = (squares_a - n_a * mean_a ** 2) + (total_squares - squares_a - n_b * mean_b ** 2)
        flat = (within <= 1e-12 * total_squares) | ~usable[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (mean_a - mean_b) / np.sqrt(np.where(flat, 1.0, within) / (n - 2) * (1.0 / n_a + 1.0 / n_b))
        out[flat] = 0.0
        return out

    return t, n - 2


def _sign_arrangements(n, exact, count, chunk, rng):
    """Chunks of arrangements x units, +1 or -1."""
    if exact:
        for start in range(0, count, chunk):
            codes = np.arange(start, min(count, start + chunk), dtype=np.int64)
            yield 1.0 - 2.0 * ((codes[:, None] >> np.arange(n)) & 1)
        return
    for start in range(0, count, chunk):
        yield rng.integers(0, 2, (min(chunk, count - start), n)) * 2.0 - 1.0


def _group_arrangements(groups, exact, count, chunk, rng):
    """Chunks of arrangements x units, 1 for the units dealt into the first group."""
    n, n_a = len(groups), int(groups.sum())
    if exact:
        deals = itertools.combinations(range(n), n_a)
        while True:
            block = list(itertools.islice(deals, chunk))
            if not block:
                return
            out = np.zeros((len(block), n))
            out[np.arange(len(block))[:, None], np.array(block, dtype=np.intp)] = 1.0
            yield out
    for start in range(0, count, chunk):
        yield rng.permuted(np.tile(groups.astype(np.float64), (min(chunk, count - start), 1)), axis=1)


def cluster_test(members, time, groups=None, tested=None, cluster_p=CLUSTER_P, permutations=PERMUTATIONS, seed=0):
    """
    A cluster-based permutation test of one family.

    Parameters
    ----------
    members : array, members x units x time (or units x time for one member)
        The traces; the same units, in the same order, for every member. A unit without a finite trace of a member (a row of NaN) is left out of that member.
    time : array
        The time of every column.
    groups : booleans, one per unit, or None
        None: the traces (or paired differences) are tested against zero. Otherwise the units where True are compared with those where False, and a positive
        sign means the True ones are higher.
    tested : booleans, one per time point, or None for all
        Only these are tested; a cluster cannot reach across the others.
    cluster_p, permutations, seed
        See the module's description.

    Returns
    -------
    dict with
        clusters        [{"member", "first", "last", "start_s", "end_s", "sign", "mass", "p"}], by member and time (every cluster, whatever its p)
        sizes           per member: the units against zero, or [units in the first group, units in the second]
        tested_members  per member: whether it had units enough (2 against zero; 3, both groups present, for two groups)
        n_arrangements  how many arrangements p is a share of
        exact           whether they are all there are
        p_smallest      per member: the smallest p its units can give (NaN for a member that could not be tested)
    """
    values = np.array(members, dtype=np.float64)
    if values.ndim == 2:
        values = values[None]
    n_members, n_units, n_time = values.shape
    time = np.asarray(time, dtype=np.float64)
    tested = np.ones(n_time, bool) if tested is None else np.asarray(tested, bool)
    present = np.isfinite(values[:, :, tested]).all(axis=2) if tested.any() else np.zeros((n_members, n_units), bool)
    values = np.where(np.isfinite(values) & tested, values, 0.0)
    if groups is None:
        counts = present.sum(axis=1)
        sizes = [int(n) for n in counts]
        able = counts >= 2
    else:
        groups = np.asarray(groups, bool)
        n_a, n_b = (present & groups).sum(axis=1), (present & ~groups).sum(axis=1)
        sizes = [[int(a), int(b)] for a, b in zip(n_a, n_b)]
        able = (n_a >= 1) & (n_b >= 1) & (n_a + n_b >= 3)
    out = {"clusters": [], "sizes": sizes, "tested_members": [bool(v) for v in able], "n_arrangements": 0, "exact": True,
           "p_smallest": [float("nan")] * n_members}
    if not able.any():
        return out

    taking_part = present[able].any(axis=0)
    values, present = values[:, taking_part], present[:, taking_part]
    n = int(taking_part.sum())
    if groups is not None:
        groups = groups[taking_part]
    statistic, threshold = {}, {}
    for k in np.flatnonzero(able):
        own = np.where(present[k][:, None], values[k], 0.0)
        statistic[k], df = (_against_zero if groups is None else _between)(own, present[k])
        threshold[k] = float(st.t.isf(cluster_p / 2.0, df))

    possible = 2 ** n if groups is None else math.comb(n, int(groups.sum()))
    exact = possible <= permutations
    count = possible if exact else int(permutations)
    observed = (np.ones((1, n)) if groups is None else groups[None, :].astype(np.float64))
    found = []
    for k in statistic:
        t = statistic[k](observed)[0]
        sign = np.where(t > threshold[k], 1, np.where(t < -threshold[k], -1, 0))
        for first, last, way in _runs(sign):
            found.append({"member": int(k), "first": first, "last": last, "start_s": float(time[first]), "end_s": float(time[last]), "sign": way,
                          "mass": float(np.abs(t[first:last + 1]).sum())})
    if found:
        masses = np.array([c["mass"] for c in found])
        reach = masses * (1.0 - 1e-9)                      # (rounding must not drop the observed arrangement itself)
        as_large = np.zeros(len(found), dtype=np.int64)
        chunk = max(1, _CHUNK_VALUES // max(n_time, 1))
        rng = np.random.default_rng(seed)
        arrangements = _sign_arrangements(n, exact, count, chunk, rng) if groups is None else _group_arrangements(groups, exact, count, chunk, rng)
        for block in arrangements:
            largest = np.zeros(len(block))
            for k in statistic:
                t = statistic[k](block)
                for signed in (t, -t):
                    largest = np.maximum(largest, _largest_run(np.where(signed > threshold[k], signed, 0.0)))
            as_large += (largest[:, None] >= reach).sum(axis=0)
        for cluster, number in zip(found, as_large):
            cluster["p"] = float(number / count) if exact else float((number + 1) / (count + 1))
    smallest = out["p_smallest"]
    for k in statistic:
        smallest[k] = _floor(present[k], groups)
        if not exact:
            smallest[k] = max(smallest[k], 1.0 / (count + 1))
    out.update(clusters=sorted(found, key=lambda c: (c["member"], c["first"])), n_arrangements=int(count), exact=bool(exact))
    return out


def _floor(present, groups):
    """The share of all arrangements that give a member the statistic observed or its opposite: no p of it can be smaller. `present` says which units the
    member has."""
    n, own = len(present), int(present.sum())
    if groups is None:
        return min(1.0, 2.0 ** (1 - own))
    first = int(groups.sum())
    own_first, own_second = int((present & groups).sum()), int((present & ~groups).sum())

    def deals(dealt_first):                  # arrangements giving the member's own units a split with this many in the first group
        rest = first - dealt_first
        return math.comb(n - own, rest) if 0 <= rest <= n - own else 0

    return min(1.0, (deals(own_first) + deals(own_second)) / math.comb(n, first))


# ---- the bootstrap interval ----------------------------------------------------------------------
def least_units(alpha=0.05):
    """The fewest units a bootstrap interval is given for: the first n with 2^(1-n) <= alpha."""
    n = 2
    while 2.0 ** (1 - n) > alpha * (1 + 1e-12):
        n += 1
    return n


def expanded_tail(n, alpha=0.05):
    """The share of the bootstrap distribution left out on each side by the expanded percentile interval of level 1 - alpha with n units (Hesterberg 2015):
    narrower than alpha / 2, as the percentile interval of a small sample is too short."""
    return float(st.norm.cdf(-math.sqrt(n / (n - 1)) * st.t.isf(alpha / 2.0, n - 1)))


def bootstrap_interval(units, alpha=0.05, resamples=RESAMPLES, seed=0):
    """The mean of units x time and its bootstrap interval at level 1 - alpha: {"n", "mean", "lower", "upper"}, or None with fewer than least_units(alpha)
    units. A unit with a non-finite value is left out."""
    units = np.asarray(units, dtype=np.float64)
    units = units[np.isfinite(units).all(axis=1)] if units.ndim == 2 else units.reshape(0, 0)
    n = len(units)
    if n < least_units(alpha):
        return None
    drawn = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=int(resamples))      # how often each unit is in each resample
    means = drawn.astype(np.float64) @ units / n
    tail = expanded_tail(n, alpha)
    lower, upper = np.quantile(means, [tail, 1.0 - tail], axis=0)
    return {"n": n, "mean": units.mean(axis=0), "lower": lower, "upper": upper}


def bootstrap_periods(units, time, tested=None, alpha=0.05, resamples=RESAMPLES, consecutive_s=0.0, seed=0):
    """bootstrap_interval, and where it stays off zero: it adds
        excludes_zero   booleans: the interval lies wholly above or wholly below zero
        sustained       booleans: it has done so, on the same side and at tested times, for at least consecutive_s
        periods         [{"first", "last", "start_s", "end_s", "sign"}] of the sustained stretches
    None with too few units."""
    band = bootstrap_interval(units, alpha, resamples, seed)
    if band is None:
        return None
    time = np.asarray(time, dtype=np.float64)
    tested = np.ones(len(time), bool) if tested is None else np.asarray(tested, bool)
    sign = np.where(band["lower"] > 0, 1, np.where(band["upper"] < 0, -1, 0))
    step = float(np.median(np.diff(time))) if len(time) > 1 else 0.0
    needed = max(1, int(math.ceil(consecutive_s / step - 1e-6))) if step > 0 else 1
    sustained = np.zeros(len(time), bool)
    periods = []
    for first, last, way in _runs(np.where(tested, sign, 0)):
        if last - first + 1 >= needed:
            sustained[first:last + 1] = True
            periods.append({"first": first, "last": last, "start_s": float(time[first]), "end_s": float(time[last]), "sign": way})
    band.update(excludes_zero=sign != 0, sustained=sustained, periods=periods)
    return band


# ---- in words ------------------------------------------------------------------------------------
def periods_text(periods):
    """"0.24 to 3.36 s above zero (p = 0.0286); ...": periods as cluster_test or bootstrap_periods give them (those with a p carry it)."""
    out = []
    for one in periods:
        text = f"{one['start_s']:.4g} to {one['end_s']:.4g} s {'above' if one['sign'] > 0 else 'below'}"
        if one.get("p") is not None:
            text += " (p < 0.0001)" if one["p"] < 1e-4 else f" (p = {one['p']:.4f})"
        out.append(text)
    return "; ".join(out)


def cluster_method_text(settings):
    """How a cluster-based permutation test was made, to go into a methods paragraph."""
    return (f"cluster-based permutation tests (Maris & Oostenveld 2007): t at every time point, neighbouring points beyond the two-sided p < "
            f"{settings.cluster_p:g} threshold on the same side joined into clusters, and each cluster's mass (the sum of |t|) compared with the largest mass "
            f"in each rearrangement (all of them where there were no more than {settings.permutations:,}, else {settings.permutations:,} random ones, seed "
            f"{settings.seed})")


def bootstrap_method_text(settings, alpha, consecutive_s):
    """How a bootstrap interval was made, to go into a methods paragraph."""
    return (f"bootstrap {100 * (1 - alpha):g}% intervals of the mean ({settings.resamples:,} resamples of the units, expanded percentile intervals "
            f"(Hesterberg 2015), seed {settings.seed}), a period counted where the interval stayed on one side of zero for at least {consecutive_s:.3g} s "
            "(Jean-Richard-dit-Bressel, Clifford & McNally 2020)")
