# Versions

Projects are updated as my knowledge improves. Nothing is overwritten: version 1 of every project is
the notebook as first published (git tag `v1`), and it is the version in this repository. Each later
version is a separate, dated notebook. Those notebooks are not in this repository; their results are
on the project pages of my site. A version number goes up when the method or the conclusion changes, not for edits
to wording.

| Project | Version | Date | Notebook | What changed |
|---|---|---|---|---|
| Regression strategies | 1 | 2026 | `regression_models_comparison.ipynb` | Five models on momentum features, long or cash, against an equal-weight benchmark |
| | 2 | 2026-11-11 | not in this repository | Index membership by date, trading costs, sector-relative ranking with a long-short test, 21-day horizon, significance tests |
| | 3 | 2026-11-30 | not in this repository | Can the fit be trusted? Six residual diagnostics, standard errors that allow for stocks sharing a day, mean-response against prediction intervals, out-of-sample R² with an interval |
| Time-series features | 1 | 2026 | `time_series.ipynb` | Seven price features for AAPL, charted and exported |
| | 2 | 2026-11-11 | not in this repository | Tests whether the seven features predict returns or volatility, on AAPL and across the S&P 500 |
| | 3 | 2026-11-11 | not in this repository | Eight new features (risk, market state, earnings events, relative return) against a pass mark fixed in advance |
| | 4 | 2026-11-11 | not in this repository | Confirms the fear-and-return finding on new periods; a volatility model, an honest price range, and sizing by forecast risk |
| DQN trading agent | 1 | 2026 | `rl_trading_agent.ipynb` | |
| GBM options agent | 1 | 2026 | `gbm_options_rl_agent.ipynb` | GBM pricing, five volatility forecasts, DQN options agent |
| | 2 | 2026-11-11 | not in this repository | Formal comparison of the five forecasts, bias tests, combinations, and whether they time the premium |
| | 3 | Nov 2026 | not in this repository | Seven markets, and what a better forecast buys |
| | 4 | 2026-11-30 | not in this repository | Version 1's agent trained from thirty more random seeds; the GARCH(1,1) adequacy check (Ljung-Box before and after scaling) and its persistence |
| Anomaly detection and regime change | 1 | in progress | `regime_detection_research.ipynb` (not yet published) | |
| Risk parity | 1 | 2026 | `risk_parity_backtest.ipynb` | |
| Shared library | 1 | 2026 | `func_lib.py` | |
| | 2 | Nov 2026 | `quantlib/` | The library split into a `quantlib/` package of ten modules |
| | 3 | Nov 2026 | `quantlib/` | All code in `quantlib/`, data in `data/` |
| | 4 | 2026-11-30 | not in this repository | `diagnostics.py` and `seeds.py` added, with tests of the diagnostics against statsmodels |
| | 5 | 2026-11-30 | `quantlib/` | The public copy holds the modules the five notebooks need; the six research modules of the revisions are kept out of this repository |

Research modules written for the revisions, not in this repository: `sp500_panel.py`, `vol_eval.py`,
`ts_features.py`, `range_forecast.py`, `diagnostics.py`, `seeds.py`.
