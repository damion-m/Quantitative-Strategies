"""Diagnostics for a fitted model: is the fit telling the truth about its own uncertainty?

Plain functions on numpy arrays, added with the diagnostic revisions (regression version 3,
GBM options version 4).

    ols                  least squares with everything the diagnostics need (residuals, leverage)
    studentized          residuals scaled by their own standard error
    cooks_distance       how far one row moves the whole fit
    vif                  variance inflation factor of each predictor
    breusch_pagan        does the residual variance depend on the predictors?
    clustered_se         coefficient standard errors when rows of the same group share a shock
    pairwise_correlation average correlation between residuals of the same group
    ljung_box            is a series autocorrelated over the first m lags?
    binned               the mean and spread of y inside quantile bins of x
    interval_half_widths 95% half-widths: where the average response lies, and where one outcome lies
    oos_r2               out-of-sample R-squared against a fixed benchmark forecast
    paired_difference    mean difference of two aligned series with a serial-correlation-robust error
    garch_adequacy       Ljung-Box on squared returns before and after scaling by fitted variance
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def ols(X: np.ndarray, y: np.ndarray) -> dict:
    """Least squares of y on X (X must already hold a column of ones).

    Returns beta, fitted, resid, s2 (residual variance with n - k degrees of freedom), XtX_inv,
    leverage (the diagonal of the hat matrix, without forming the matrix) and r2."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    fitted = X @ beta
    resid = y - fitted
    s2 = float(resid @ resid / (n - k))
    leverage = np.einsum('ij,jk,ik->i', X, XtX_inv, X)
    r2 = 1 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    return {'beta': beta, 'fitted': fitted, 'resid': resid, 's2': s2, 'XtX_inv': XtX_inv, 'leverage': leverage, 'r2': r2, 'n': n, 'k': k}


def studentized(fit: dict) -> np.ndarray:
    """Internally studentized residuals: e_i / (s * sqrt(1 - h_i)). About N(0, 1) if the model's
    assumptions hold, so values beyond 3 should be about 0.27% of rows."""
    return fit['resid'] / np.sqrt(fit['s2'] * (1 - fit['leverage']))


def cooks_distance(fit: dict) -> np.ndarray:
    """Cook's distance: r_i^2 * h_i / (k * (1 - h_i)). Large when a row has both a large residual and high leverage."""
    r, h = studentized(fit), fit['leverage']
    return r ** 2 * h / (fit['k'] * (1 - h))


def vif(X: np.ndarray, names: Sequence[str]) -> Dict[str, float]:
    """Variance inflation factor of each column of X (X without the constant): 1 / (1 - R^2 of that
    column on the others). 1 means unrelated to the others; above 5 to 10 is the usual warning."""
    X = np.asarray(X, float)
    out = {}
    for j, name in enumerate(names):
        others = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        out[name] = float(1 / (1 - ols(others, X[:, j])['r2']))
    return out


def breusch_pagan(fit: dict, X: np.ndarray) -> dict:
    """Breusch-Pagan test (Koenker's form): regress squared residuals on X; LM = n * R^2 ~ chi2(k - 1)
    when the residual variance does not depend on X."""
    lm = fit['n'] * ols(X, fit['resid'] ** 2)['r2']
    df = X.shape[1] - 1
    return {'lm': float(lm), 'df': int(df), 'p': float(stats.chi2.sf(lm, df))}


def clustered_se(X: np.ndarray, fit: dict, groups: np.ndarray) -> np.ndarray:
    """Cluster-robust standard errors of the coefficients: rows in the same group (here, the same
    day) may share a shock. V = (X'X)^-1 [sum_g X_g' e_g e_g' X_g] (X'X)^-1, with the usual
    small-sample factor G / (G - 1) * (n - 1) / (n - k)."""
    X = np.asarray(X, float)
    codes, _ = pd.factorize(groups)
    G = int(codes.max()) + 1
    scores = X * fit['resid'][:, None]
    sums = np.zeros((G, X.shape[1]))
    np.add.at(sums, codes, scores)
    meat = sums.T @ sums
    V = fit['XtX_inv'] @ meat @ fit['XtX_inv'] * (G / (G - 1)) * ((fit['n'] - 1) / (fit['n'] - fit['k']))
    return np.sqrt(np.diag(V))


def cluster_covariance(X: np.ndarray, fit: dict, groups: np.ndarray) -> np.ndarray:
    """The full cluster-robust covariance matrix behind clustered_se."""
    X = np.asarray(X, float)
    codes, _ = pd.factorize(groups)
    G = int(codes.max()) + 1
    sums = np.zeros((G, X.shape[1]))
    np.add.at(sums, codes, X * fit['resid'][:, None])
    return fit['XtX_inv'] @ (sums.T @ sums) @ fit['XtX_inv'] * (G / (G - 1)) * ((fit['n'] - 1) / (fit['n'] - fit['k']))


def pairwise_correlation(resid: np.ndarray, groups: np.ndarray) -> float:
    """Average correlation between two different residuals of the same group:
    sum_g [(sum e)^2 - sum e^2] / sum_g [(n_g - 1) * sum e^2]. Zero if rows are independent."""
    df = pd.DataFrame({'e': resid, 'g': groups})
    g = df.groupby('g')['e'].agg(total='sum', n='count', sq=lambda e: float((e ** 2).sum()))
    return float((g['total'] ** 2 - g['sq']).sum() / ((g['n'] - 1) * g['sq']).sum())


def ljung_box(x, lags: int) -> dict:
    """Ljung-Box Q = n (n + 2) sum_{k=1..m} r_k^2 / (n - k), compared with chi2(m). Null: no
    autocorrelation in the first m lags. Applied to a model's residuals the reference distribution
    is approximate."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    d = x - x.mean()
    denom = float(d @ d)
    r = np.array([float(d[k:] @ d[:-k]) / denom for k in range(1, lags + 1)])
    q = float(n * (n + 2) * (r ** 2 / (n - np.arange(1, lags + 1))).sum())
    return {'q': q, 'lags': int(lags), 'p': float(stats.chi2.sf(q, lags)), 'critical_5pct': float(stats.chi2.ppf(0.95, lags)), 'lag1': float(r[0])}


def binned(x, y, bins: int = 20) -> pd.DataFrame:
    """Quantile bins of x: the mean of x, and the mean, standard error and standard deviation of y in each."""
    df = pd.DataFrame({'x': np.asarray(x, float), 'y': np.asarray(y, float)})
    df['bin'] = pd.qcut(df['x'], bins, labels=False, duplicates='drop')
    g = df.groupby('bin')
    out = pd.DataFrame({'x': g['x'].mean(), 'mean': g['y'].mean(), 'sd': g['y'].std(), 'n': g['y'].size()})
    out['se'] = out['sd'] / np.sqrt(out['n'])
    return out.reset_index(drop=True)


def interval_half_widths(x0: np.ndarray, fit: dict, cluster_cov: np.ndarray = None, level: float = 0.95) -> dict:
    """Half-widths at the point x0 (with its leading 1).

    mean      where the AVERAGE response at x0 lies: z * s * sqrt(x0' (X'X)^-1 x0)
    predict   where ONE new outcome at x0 lies: z * s * sqrt(1 + x0' (X'X)^-1 x0); the extra 1 is the
              outcome's own noise, which no amount of data removes
    mean_cluster   the first, with the cluster-robust covariance in place of s^2 (X'X)^-1
    Both classical widths assume independent normal errors with one variance."""
    z = stats.norm.ppf(0.5 + level / 2)
    h0 = float(x0 @ fit['XtX_inv'] @ x0)
    out = {'fitted': float(x0 @ fit['beta']), 'mean': float(z * np.sqrt(fit['s2'] * h0)), 'predict': float(z * np.sqrt(fit['s2'] * (1 + h0)))}
    if cluster_cov is not None:
        out['mean_cluster'] = float(z * np.sqrt(x0 @ cluster_cov @ x0))
    return out


def oos_r2(y, forecast, benchmark) -> float:
    """1 - sum (y - forecast)^2 / sum (y - benchmark)^2 on data the model did not see. Negative
    means the fixed benchmark forecast was closer."""
    y, forecast = np.asarray(y, float), np.asarray(forecast, float)
    return float(1 - ((y - forecast) ** 2).sum() / ((y - benchmark) ** 2).sum())


def newey_west_se(x, lags: int) -> float:
    """Standard error of the mean of a serially correlated series (Bartlett weights)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    d = x - x.mean()
    v = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(np.sqrt(max(v, 0.0) / n))


def paired_difference(a: pd.Series, b: pd.Series, lags: int) -> dict:
    """Mean of a - b on the dates both have, its Newey-West standard error and t-statistic."""
    d = (a - b).dropna()
    se = newey_west_se(d.to_numpy(), lags)
    return {'difference': float(d.mean()), 'se': se, 't': float(d.mean() / se) if se > 0 else np.nan, 'n': int(len(d))}


def garch_variance(returns, omega: float, alpha: float, beta: float, h0: float) -> np.ndarray:
    """The GARCH(1,1) variance path: h_t = omega + alpha * r_{t-1}^2 + beta * h_{t-1}, h_0 given."""
    r = np.asarray(returns, float)
    h = np.empty(len(r))
    h[0] = h0
    for t in range(1, len(r)):
        h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]
    return h


def garch_adequacy(returns, h, lags: int = 15) -> dict:
    """The check in Hull (Options, Futures, and Other Derivatives, section 23.5): if the model has
    explained the clustering of volatility, squared returns scaled by the fitted variance, u^2 / h,
    should show no autocorrelation, where the raw squared returns show a great deal."""
    r, h = np.asarray(returns, float), np.asarray(h, float)
    return {'squared_returns': ljung_box(r ** 2, lags), 'scaled': ljung_box(r ** 2 / h, lags)}
