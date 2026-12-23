"""
The time-resolved tests (analysis/timewise.py): the cluster-based permutation checked against a plain loop over every arrangement with scipy's t tests, its
floors and its error rate when there is nothing; the bootstrap interval, its tails and the consecutive rule.
"""

import itertools
import unittest

import numpy as np
import scipy.stats as st

from PyATCLI.analysis import timewise as T


def _clusters_by_hand(t, crit, tested):
    """[(first, last, sign, mass)] of one trace of t values, found one point at a time."""
    out, k, n = [], 0, len(t)
    while k < n:
        sign = 1 if tested[k] and t[k] > crit else -1 if tested[k] and t[k] < -crit else 0
        if not sign:
            k += 1
            continue
        end = k
        while end + 1 < n and tested[end + 1] and sign * t[end + 1] > crit:
            end += 1
        out.append((k, end, sign, float(np.abs(t[k:end + 1]).sum())))
        k = end + 1
    return out


def _t_by_hand(values, groups, signs=None):
    """The t trace of one member (units x time) from scipy: against zero after flipping signs, or between two groups."""
    have = np.isfinite(values).all(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if groups is None:
            x = values[have] * signs[have, None]
            t = st.ttest_1samp(x, 0.0, axis=0).statistic
            df = len(x) - 1
        else:
            a, b = values[have & groups], values[have & ~groups]
            t = st.ttest_ind(a, b, axis=0, equal_var=True).statistic
            df = len(a) + len(b) - 2
    return np.nan_to_num(t), df


def _brute_force(members, groups=None, tested=None, cluster_p=0.05):
    """The p of every observed cluster from every arrangement, the slow way: [(member, first, last, sign, mass, p)]."""
    n_members, n, n_time = members.shape
    tested = np.ones(n_time, bool) if tested is None else tested
    if groups is None:
        arrangements = [np.array(s, float) for s in itertools.product([1.0, -1.0], repeat=n)]
    else:
        arrangements = []
        for chosen in itertools.combinations(range(n), int(groups.sum())):
            deal = np.zeros(n, bool)
            deal[list(chosen)] = True
            arrangements.append(deal)

    def clusters(arrangement):
        found = []
        for k in range(n_members):
            if groups is None:
                t, df = _t_by_hand(members[k], None, arrangement)
            else:
                t, df = _t_by_hand(members[k], arrangement)
            found += [(k, *c) for c in _clusters_by_hand(t, st.t.isf(cluster_p / 2, df), tested)]
        return found

    observed = clusters(np.ones(n) if groups is None else groups)
    largest = np.array([max((c[4] for c in clusters(a)), default=0.0) for a in arrangements])
    return [(*c, float((largest >= c[4] * (1 - 1e-9)).mean())) for c in observed]


def _traces(n_members, n, n_time, seed, effect=0.0, where=slice(10, 20)):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (n_members, n, n_time + 4))
    smooth = (noise[..., :-4] + noise[..., 1:-3] + noise[..., 2:-2] + noise[..., 3:-1] + noise[..., 4:]) / 5 ** 0.5      # neighbours that go together
    smooth[0, :, where] += effect
    return smooth


TIME = np.arange(30) * 0.1


class TestClusterAgainstABruteForce(unittest.TestCase):
    def _same(self, result, expected, time):
        got = [(c["member"], c["first"], c["last"], c["sign"], c["mass"], c["p"]) for c in result["clusters"]]
        expected = sorted(expected, key=lambda c: (c[0], c[1]))
        self.assertEqual([g[:4] for g in got], [e[:4] for e in expected])
        np.testing.assert_allclose([g[4] for g in got], [e[4] for e in expected], rtol=1e-9)
        np.testing.assert_allclose([g[5] for g in got], [e[5] for e in expected], rtol=0, atol=1e-12)
        for c in result["clusters"]:
            self.assertEqual((c["start_s"], c["end_s"]), (time[c["first"]], time[c["last"]]))

    def test_against_zero_two_members(self):
        for seed in range(6):
            x = _traces(2, 7, 30, seed, effect=1.4)
            result = T.cluster_test(x, TIME)
            self._same(result, _brute_force(x), TIME)
            self.assertEqual((result["n_arrangements"], result["exact"], result["p_smallest"]), (128, True, [2 / 128, 2 / 128]))
            self.assertEqual(result["sizes"], [7, 7])

    def test_against_zero_with_a_unit_missing_and_a_window_left_out(self):
        tested = T.outside(TIME, 1.2, 1.5)
        self.assertEqual(int((~tested).sum()), 4)
        for seed in range(6):
            x = _traces(2, 7, 30, seed + 20, effect=1.6)
            x[1, 3] = np.nan
            result = T.cluster_test(x, TIME, tested=tested)
            self._same(result, _brute_force(x, tested=tested), TIME)
            self.assertEqual((result["sizes"], result["p_smallest"]), ([7, 6], [2 / 128, 2 / 64]))
            for c in result["clusters"]:
                self.assertTrue(tested[c["first"]:c["last"] + 1].all())

    def test_two_groups(self):
        groups = np.array([True, False, True, False, True, False, True, False])
        for seed in range(6):
            x = _traces(2, 8, 30, seed + 40)
            x[0, groups, 8:22] += 1.8
            x += 50.0                                                             # a shift of everything changes nothing
            result = T.cluster_test(x, TIME, groups=groups)
            self._same(result, _brute_force(x, groups=groups), TIME)
            self.assertEqual((result["n_arrangements"], result["p_smallest"]), (70, [2 / 70, 2 / 70]))
            self.assertEqual(result["sizes"], [[4, 4], [4, 4]])

    def test_two_groups_of_different_sizes_with_a_unit_missing(self):
        groups = np.array([True, True, True, False, False, False, False, False])
        for seed in range(4):
            x = _traces(2, 8, 30, seed + 60)
            x[0, groups, 5:15] += 2.0
            x[1, 4] = np.nan
            result = T.cluster_test(x, TIME, groups=groups)
            self._same(result, _brute_force(x, groups=groups), TIME)
            self.assertEqual((result["n_arrangements"], result["p_smallest"]), (56, [1 / 56, 1 / 56]))
            self.assertEqual(result["sizes"], [[3, 5], [3, 4]])

    def test_a_clear_effect_reaches_the_floor(self):
        x = _traces(1, 8, 30, 3, effect=8.0)
        result = T.cluster_test(x[0], TIME)                                       # (units x time: one member)
        best = min(result["clusters"], key=lambda c: c["p"])
        self.assertEqual(best["p"], result["p_smallest"][0])
        self.assertLessEqual(best["first"], 10)
        self.assertGreaterEqual(best["last"], 19)
        self.assertEqual(best["sign"], 1)


class TestClusterLimits(unittest.TestCase):
    def test_the_floors(self):
        self.assertEqual(T.cluster_test(_traces(1, 2, 30, 1, 9.0), TIME)["p_smallest"], [0.5])
        self.assertEqual(T.cluster_test(_traces(1, 4, 30, 1, 9.0), TIME)["p_smallest"], [0.125])
        groups = np.arange(8) < 4
        self.assertAlmostEqual(T.cluster_test(_traces(1, 8, 30, 1), TIME, groups=groups)["p_smallest"][0], 2 / 70)

    def test_the_floor_of_a_member_with_units_missing_is_the_one_it_can_reach(self):
        groups = np.arange(8) < 4
        x = _traces(2, 8, 30, 2)
        x[0, groups, 10:20] += 30.0                       # as far apart as can be
        x[1, groups, 10:20] += 30.0
        x[1, 0] = np.nan
        x[1, 7] = np.nan                                   # member 1 has three against three: of the 70 deals, 2 + 2 give its units that split or its opposite
        result = T.cluster_test(x, TIME, groups=groups)
        self.assertAlmostEqual(result["p_smallest"][1], 4 / 70)
        best = {k: min(c["p"] for c in result["clusters"] if c["member"] == k) for k in (0, 1)}
        self.assertGreaterEqual(best[1], result["p_smallest"][1] - 1e-12)
        self.assertAlmostEqual(best[0], 2 / 70)

    def test_too_few_units(self):
        one = T.cluster_test(_traces(1, 1, 30, 1, 9.0), TIME)
        self.assertEqual((one["clusters"], one["tested_members"], one["n_arrangements"]), ([], [False], 0))
        self.assertTrue(np.isnan(one["p_smallest"][0]))
        two = T.cluster_test(_traces(1, 2, 30, 1), TIME, groups=np.array([True, False]))
        self.assertEqual(two["tested_members"], [False])
        nothing = T.cluster_test(_traces(1, 8, 30, 1), TIME, tested=np.zeros(30, bool))
        self.assertEqual(nothing["clusters"], [])

    def test_random_arrangements_can_be_repeated(self):
        x = _traces(1, 20, 30, 5, effect=0.9)
        first = T.cluster_test(x, TIME, permutations=500, seed=7)
        again = T.cluster_test(x, TIME, permutations=500, seed=7)
        self.assertEqual(first["clusters"], again["clusters"])
        self.assertEqual((first["exact"], first["n_arrangements"], first["p_smallest"]), (False, 500, [1 / 501]))
        for c in first["clusters"]:
            self.assertAlmostEqual(c["p"] * 501, round(c["p"] * 501))
        groups = np.arange(30) % 2 == 0
        y = _traces(1, 30, 30, 6)
        y[0, groups, 10:20] += 1.5
        dealt = T.cluster_test(y, TIME, groups=groups, permutations=999, seed=1)
        self.assertFalse(dealt["exact"])
        self.assertLess(min(c["p"] for c in dealt["clusters"]), 0.01)

    def test_with_nothing_there_false_clusters_stay_rare(self):
        hits = {"zero": 0, "groups": 0}
        groups = np.arange(10) < 5
        for seed in range(300):
            x = _traces(2, 8, 30, 1000 + seed)
            hits["zero"] += any(c["p"] < 0.05 for c in T.cluster_test(x, TIME)["clusters"])
            y = _traces(2, 10, 30, 5000 + seed)
            hits["groups"] += any(c["p"] < 0.05 for c in T.cluster_test(y, TIME, groups=groups)["clusters"])
        for what, n in hits.items():
            self.assertLess(n / 300, 0.09, (what, n))                               # nominal 0.05 over both members and every time point

    def test_values_stay_exact_on_a_large_offset(self):
        groups = np.arange(8) < 4
        x = _traces(1, 8, 30, 9)
        x[0, groups, 10:20] += 2.0
        self.assertEqual([c["p"] for c in T.cluster_test(x, TIME, groups=groups)["clusters"]],
                         [c["p"] for c in T.cluster_test(x + 1e6, TIME, groups=groups)["clusters"]])


class TestBootstrap(unittest.TestCase):
    def test_the_fewest_units(self):
        self.assertEqual((T.least_units(0.05), T.least_units(0.01), T.least_units(0.1)), (6, 8, 5))
        self.assertIsNone(T.bootstrap_interval(np.ones((5, 10))))
        self.assertIsNotNone(T.bootstrap_interval(np.ones((6, 10))))

    def test_the_tails_move_out_for_small_samples(self):
        self.assertAlmostEqual(T.expanded_tail(10), st.norm.cdf(-np.sqrt(10 / 9) * 2.2621571628), places=10)
        self.assertLess(T.expanded_tail(6), T.expanded_tail(20))
        self.assertLess(T.expanded_tail(20), 0.025)
        self.assertAlmostEqual(T.expanded_tail(100_000), 0.025, places=4)

    def test_it_is_close_to_the_t_interval_of_normal_data(self):
        rng = np.random.default_rng(4)
        x = rng.normal(1.0, 1.0, (25, 40))
        band = T.bootstrap_interval(x, resamples=20_000, seed=1)
        half = st.t.ppf(0.975, 24) * x.std(axis=0, ddof=1) / 5
        self.assertEqual(band["n"], 25)
        np.testing.assert_allclose(band["mean"], x.mean(axis=0))
        np.testing.assert_allclose((band["upper"] - band["lower"]) / 2, half, rtol=0.2)
        self.assertLess(abs(np.mean((band["upper"] - band["lower"]) / 2 / half) - 1), 0.06)
        again = T.bootstrap_interval(x, resamples=20_000, seed=1)
        np.testing.assert_array_equal(again["lower"], band["lower"])

    def test_a_unit_with_a_gap_is_left_out(self):
        x = np.ones((8, 10))
        x[2, 4] = np.nan
        self.assertEqual(T.bootstrap_interval(x)["n"], 7)

    def test_a_period_has_to_last(self):
        rng = np.random.default_rng(0)
        time = np.round(np.arange(0, 10, 0.1), 10)
        x = rng.normal(0, 0.05, (10, 100))
        x[:, 20:23] += 3.0                        # 0.3 s: too short
        x[:, 40:60] += 3.0                        # 2 s
        x[:, 80:95] -= 3.0                        # 1.5 s, below
        found = T.bootstrap_periods(x, time, consecutive_s=0.5)
        long = [(p["start_s"], p["end_s"], p["sign"]) for p in found["periods"] if p["end_s"] - p["start_s"] > 1]
        self.assertEqual(long, [(4.0, 5.9, 1), (8.0, 9.4, -1)])
        self.assertTrue(found["excludes_zero"][20:23].all())
        self.assertFalse(found["sustained"][20:23].any())
        self.assertTrue(found["sustained"][40:60].all())
        left_out = T.bootstrap_periods(x, time, tested=T.outside(time, 4.0, 7.0), consecutive_s=0.5)
        self.assertFalse(left_out["sustained"][40:60].any())
        self.assertTrue(left_out["sustained"][80:95].all())

    def test_five_samples_are_the_half_second(self):
        time = np.arange(0, 4, 0.1)
        x = np.zeros((6, 40))
        x += np.linspace(-0.01, 0.01, 6)[:, None]
        x[:, 10:14] += 1.0
        x[:, 20:25] += 1.0
        found = T.bootstrap_periods(x, time, consecutive_s=0.5)
        self.assertEqual([(p["first"], p["last"]) for p in found["periods"]], [(20, 24)])

    def test_with_nothing_there_the_interval_rarely_leaves_zero(self):
        rng = np.random.default_rng(11)
        for n, most in ((6, 0.08), (10, 0.085), (30, 0.065)):
            away = [T.bootstrap_interval(rng.normal(0, 1, (n, 1)), resamples=2000, seed=k) for k in range(2000)]
            share = np.mean([b["lower"][0] > 0 or b["upper"][0] < 0 for b in away])
            self.assertLess(share, most, (n, share))
            self.assertGreater(share, 0.02, (n, share))


class TestSettings(unittest.TestCase):
    def test_only_what_differs_is_written(self):
        self.assertEqual(T.TimeTests().to_dict(), {})
        self.assertFalse(T.TimeTests().on)
        chosen = T.TimeTests(cluster=True, permutations=5000, consecutive_s=0.4)
        self.assertEqual(chosen.to_dict(), {"cluster": True, "permutations": 5000, "consecutive_s": 0.4})
        self.assertEqual(T.TimeTests.from_dict(chosen.to_dict()), chosen)
        self.assertEqual(T.TimeTests.from_dict(None), T.TimeTests())
        with self.assertRaises(ValueError):
            T.TimeTests.from_dict({"clusters": True})

    def test_problems(self):
        self.assertEqual(T.TimeTests(cluster=True, bootstrap=True).problems(), [])
        bad = T.TimeTests(cluster="yes", cluster_p=1.5, permutations=10, resamples=200, consecutive_s=-1, seed=-3)
        self.assertEqual(len(bad.problems()), 6)

    def test_the_consecutive_threshold_follows_the_filtering(self):
        self.assertEqual(T.auto_consecutive_s(0.5, 5.0), 0.5)
        self.assertEqual(T.auto_consecutive_s(0.0, 2.0), 0.5)
        self.assertEqual(T.auto_consecutive_s(0.0, None), 0.0)

    def test_periods_in_words(self):
        text = T.periods_text([{"start_s": 0.24, "end_s": 3.36, "sign": 1, "p": 2 / 70}, {"start_s": 5.0, "end_s": 6.0, "sign": -1}])
        self.assertEqual(text, "0.24 to 3.36 s above (p = 0.0286); 5 to 6 s below")


if __name__ == "__main__":
    unittest.main()
