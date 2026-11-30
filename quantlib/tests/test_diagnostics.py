"""Tests for quantlib.diagnostics: each routine is checked against an independent answer
(statsmodels, numpy's own solver, or a value worked out by hand).

Run from the repository root:
    python -m unittest discover -s quantlib/tests

No network access is needed. The comparisons with statsmodels are skipped when it is not installed.
"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))   # the repository root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

from quantlib import diagnostics as dg  # noqa: E402

try:
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
    from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
except ImportError:                     # pragma: no cover
    sm = None


def _data(n=600, groups=40, seed=0):
    """A small regression with correlated predictors, unequal variance and a shock shared within each group."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, groups, n)
    x1 = rng.normal(size=n); x2 = 0.7 * x1 + rng.normal(size=n); x3 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2, x3])
    y = X @ np.array([0.5, 1.0, -0.5, 0.2]) + rng.normal(size=groups)[g] + rng.normal(size=n) * np.exp(0.4 * x1)
    return X, y, g


class TestOLS(unittest.TestCase):
    def test_matches_numpy_and_leverage_sums_to_k(self):
        X, y, _ = _data()
        fit = dg.ols(X, y)
        np.testing.assert_allclose(fit['beta'], np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-10)
        self.assertAlmostEqual(fit['leverage'].sum(), X.shape[1], places=8)       # the trace of the hat matrix is k
        self.assertAlmostEqual(fit['r2'], np.corrcoef(fit['fitted'], y)[0, 1] ** 2, places=10)

    def test_interval_for_one_outcome_is_wider_by_the_noise(self):
        X, y, _ = _data()
        fit = dg.ols(X, y)
        w = dg.interval_half_widths(X[0], fit)
        self.assertGreater(w['predict'], w['mean'])
        self.assertAlmostEqual(w['predict'] ** 2 - w['mean'] ** 2, 1.959963984540054 ** 2 * fit['s2'], places=8)

    def test_out_of_sample_r2(self):
        y = np.array([1.0, 2.0, 4.0, 3.0])
        self.assertEqual(dg.oos_r2(y, y, 0.0), 1.0)
        self.assertEqual(dg.oos_r2(y, np.zeros(4), 0.0), 0.0)
        self.assertLess(dg.oos_r2(y, -y, 0.0), 0.0)                              # worse than the benchmark is negative


@unittest.skipIf(sm is None, 'statsmodels is not installed')
class TestAgainstStatsmodels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.g = _data()
        cls.fit = dg.ols(cls.X, cls.y)
        cls.ref = sm.OLS(cls.y, cls.X).fit()

    def test_studentized_residuals_and_cooks_distance(self):
        infl = OLSInfluence(self.ref)
        np.testing.assert_allclose(dg.studentized(self.fit), infl.resid_studentized_internal, rtol=1e-8)
        np.testing.assert_allclose(dg.cooks_distance(self.fit), infl.cooks_distance[0], rtol=1e-8)

    def test_variance_inflation_factors(self):
        ours = dg.vif(self.X[:, 1:], ['x1', 'x2', 'x3'])
        for j, name in enumerate(['x1', 'x2', 'x3'], start=1):
            self.assertAlmostEqual(ours[name], variance_inflation_factor(self.X, j), places=8)
        self.assertGreater(ours['x1'], ours['x3'])                               # x1 and x2 were built to be correlated

    def test_breusch_pagan(self):
        lm, p, _, _ = het_breuschpagan(self.ref.resid, self.X)
        ours = dg.breusch_pagan(self.fit, self.X)
        self.assertAlmostEqual(ours['lm'], lm, places=6)
        self.assertAlmostEqual(ours['p'], p, places=10)
        self.assertLess(ours['p'], 0.01)                                         # the data were built with unequal variance

    def test_cluster_robust_standard_errors(self):
        ref = sm.OLS(self.y, self.X).fit(cov_type='cluster', cov_kwds={'groups': self.g})
        np.testing.assert_allclose(dg.clustered_se(self.X, self.fit, self.g), ref.bse, rtol=1e-8)
        np.testing.assert_allclose(np.sqrt(np.diag(dg.cluster_covariance(self.X, self.fit, self.g))), ref.bse, rtol=1e-8)

    def test_ljung_box(self):
        x = np.random.default_rng(1).normal(size=500).cumsum() * 0.05 + np.random.default_rng(2).normal(size=500)
        ref = acorr_ljungbox(x, lags=[10])
        ours = dg.ljung_box(x, 10)
        self.assertAlmostEqual(ours['q'], float(ref['lb_stat'].iloc[0]), places=6)
        self.assertAlmostEqual(ours['p'], float(ref['lb_pvalue'].iloc[0]), places=10)

    def test_newey_west_standard_error_of_a_mean(self):
        rng = np.random.default_rng(3)
        e = rng.normal(size=800); x = e + 0.6 * np.roll(e, 1)                    # a moving average: serially correlated
        ref = sm.OLS(x, np.ones(len(x))).fit(cov_type='HAC', cov_kwds={'maxlags': 5, 'use_correction': False})
        self.assertAlmostEqual(dg.newey_west_se(x, 5), float(ref.bse[0]), places=10)
        self.assertGreater(dg.newey_west_se(x, 5), dg.newey_west_se(x, 0))       # positive autocorrelation widens it


class TestGroupsAndPairs(unittest.TestCase):
    def test_pairwise_correlation_recovers_a_shared_shock(self):
        rng = np.random.default_rng(4)
        g = np.repeat(np.arange(400), 50)
        e = np.sqrt(0.3) * rng.normal(size=400)[g] + np.sqrt(0.7) * rng.normal(size=len(g))     # correlation 0.3 within a group
        self.assertAlmostEqual(dg.pairwise_correlation(e, g), 0.3, delta=0.03)
        self.assertAlmostEqual(dg.pairwise_correlation(rng.normal(size=len(g)), g), 0.0, delta=0.01)

    def test_paired_difference_uses_common_dates_only(self):
        idx = pd.date_range('2020-01-01', periods=6)
        a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=idx); b = pd.Series([0.0, 1.0, 1.0, 3.0], index=idx[:4])
        out = dg.paired_difference(a, b, 0)
        self.assertEqual(out['n'], 4)
        self.assertAlmostEqual(out['difference'], 1.25)
        self.assertAlmostEqual(out['t'], out['difference'] / out['se'])

    def test_binned_keeps_every_row(self):
        x = np.arange(1000.0); out = dg.binned(x, 2 * x, bins=10)
        self.assertEqual(len(out), 10)
        self.assertEqual(int(out['n'].sum()), 1000)
        np.testing.assert_allclose(out['mean'], 2 * out['x'])


class TestGarch(unittest.TestCase):
    def test_variance_recursion_by_hand(self):
        h = dg.garch_variance([0.01, -0.02, 0.03], omega=1e-6, alpha=0.1, beta=0.8, h0=1e-4)
        self.assertAlmostEqual(h[1], 1e-6 + 0.1 * 0.01 ** 2 + 0.8 * 1e-4)
        self.assertAlmostEqual(h[2], 1e-6 + 0.1 * 0.02 ** 2 + 0.8 * h[1])

    def test_scaling_by_the_true_variance_removes_the_clustering(self):
        rng = np.random.default_rng(5)
        omega, alpha, beta, n = 2e-6, 0.10, 0.85, 4000
        r, h = np.empty(n), np.empty(n)
        h[0] = omega / (1 - alpha - beta); r[0] = np.sqrt(h[0]) * rng.normal()
        for t in range(1, n):
            h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]; r[t] = np.sqrt(h[t]) * rng.normal()
        np.testing.assert_allclose(dg.garch_variance(r, omega, alpha, beta, h[0]), h)
        out = dg.garch_adequacy(r, h, lags=15)
        self.assertGreater(out['squared_returns']['q'], 4 * out['squared_returns']['critical_5pct'])   # clustering is there
        self.assertLess(out['scaled']['q'], 2 * out['scaled']['critical_5pct'])                        # and is gone after scaling
        self.assertAlmostEqual(out['scaled']['critical_5pct'], 24.99579, places=4)


if __name__ == '__main__':
    unittest.main()
