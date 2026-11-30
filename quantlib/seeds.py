"""The options agent trained from many random seeds (GBM options agent, version 4).

Version 1 (`gbm_options_rl_agent.ipynb`) trained the network once. A network's starting weights and its
exploration are random, so one run cannot say whether the policy it found is what training finds or
what that run happened to find. This module repeats version 1's training, unchanged, from several
seeds on a frozen data snapshot, and scores every seed on the same test period.

    options_features    the feature frame of version 1, rebuilt from data/SPY_vol_snapshot.csv
    prepare             train / test split, panic filter, scaled states and market arrays
    run_seed            train EPISODES episodes from one seed; test the network after each episode
    rule_and_random     the two benchmarks of version 1 on the same test period
    describe            one row of statistics for an equity path and its trade log

Nothing here changes a setting of version 1: the configuration below is copied from its notebook.
The test period was already seen by version 1, so this measures the spread between runs. It is not
a fresh out-of-sample test.
"""
from __future__ import annotations

import os
import pathlib
import tempfile
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import func_lib
from ._common import TRADING_DAYS

DATA = pathlib.Path(__file__).resolve().parents[1] / 'data'

# ---- configuration: identical to gbm_options_rl_agent.ipynb (version 1) ----
IV_TICKER, RF_TICKER = '^VIX', '^IRX'
FIRST_FORECAST_DATE = '2010-01-01'
HORIZON = 21
MU_LOOKBACK, MU_SHRINK = 252, 0.5
TRAIN_FRACTION = 0.7
WINDOW_SIZE = 1
EPISODES = 3
BATCH_SIZE, TRAIN_EVERY = 32, 1
OPTION_CFG = dict(tenor_days=HORIZON, moneyness=0.0, cost_vol=0.01, contract_mult=100, capital=100_000,
                  max_positions=6, max_short_positions=3, short_margin_pct=0.20, min_margin_pct=0.10)
AGENT_PARAMS = dict(memory_size=5000, gamma=0.95, epsilon=1.0, epsilon_min=0.02, epsilon_decay=0.999, learning_rate=1e-3)
EDGE_THRESHOLD, SELL_EDGE_THRESHOLD = 0.05, 0.15
PANIC_IV_QUANTILE = 0.80
FEATURE_COLS = ['Close', 'SMA_20', 'SMA_50', 'RSI', 'BB_upper', 'BB_lower', 'sigma_f', 'iv', 'vrp', 'mu', 'call_edge', 'put_edge']
MARKET_DATA_COLS = {'S': 'Close', 'iv': 'iv', 'rf': 'rf', 'sigma_f': 'sigma_f', 'mu': 'mu',
                    'call_edge': 'call_edge', 'put_edge': 'put_edge', 'short_allowed': 'short_allowed'}


def options_features(snapshot: Optional[os.PathLike] = None) -> pd.DataFrame:
    """Version 1's `features` frame (one row per day from 2010), rebuilt from the frozen snapshot."""
    df = pd.read_csv(snapshot or DATA / 'SPY_vol_snapshot.csv', index_col=0, parse_dates=True)
    ohlc = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df['rf'] = df[RF_TICKER] / 100
    df['log_ret'] = np.log(df['Close']).diff()
    df = df.dropna(subset=['log_ret', 'rf', IV_TICKER])
    log_ret = df['log_ret']

    rv = func_lib.daily_variance_proxy(df).fillna(log_ret ** 2)
    target = func_lib.forward_realized_variance(log_ret, HORIZON)
    sigma_f = np.sqrt(func_lib.walk_forward_har(rv, target, FIRST_FORECAST_DATE, HORIZON) * TRADING_DAYS).rename('sigma_f')
    trailing_mu = log_ret.rolling(MU_LOOKBACK).mean() * TRADING_DAYS + 0.5 * sigma_f ** 2
    mu_t = (MU_SHRINK * trailing_mu + (1 - MU_SHRINK) * df['rf']).rename('mu')

    tech = func_lib.build_ts_features(ohlc)[['SMA_20', 'SMA_50', 'RSI', 'BB_upper', 'BB_lower']]
    features = df[['Close', 'rf']].join([sigma_f, mu_t, tech])
    features['iv'] = df[IV_TICKER] / 100
    features['vrp'] = features['iv'] - features['sigma_f']
    S, rf, T0 = features['Close'], features['rf'], HORIZON / TRADING_DAYS
    for kind in ('call', 'put'):
        market = func_lib.bs_price(S, S, T0, rf, features['iv'], kind=kind)
        model = func_lib.gbm_expected_value(S, S, T0, rf, features['mu'], features['sigma_f'], kind)
        features[f'{kind}_edge'] = model / market - 1
    return features[features.index >= pd.Timestamp(FIRST_FORECAST_DATE)].dropna()


def prepare(features: pd.DataFrame) -> dict:
    """Split, panic filter, scaler fitted on training days only, states and market arrays: as in version 1."""
    from scipy.special import expit
    from sklearn.preprocessing import StandardScaler

    features = features.copy()
    split_date = features.index[int(TRAIN_FRACTION * len(features))]
    in_train = features.index < split_date
    panic_iv = features.loc[in_train, 'iv'].quantile(PANIC_IV_QUANTILE)
    features['panic'] = (features['Close'].pct_change(HORIZON) < 0) & (features['iv'] > panic_iv)
    features['short_allowed'] = ~features['panic']
    train_df, test_df = features[in_train], features[~in_train]
    scaler = StandardScaler().fit(train_df[FEATURE_COLS])
    z = scaler.transform(features[FEATURE_COLS])
    states = np.hstack([func_lib.build_states(z, WINDOW_SIZE), expit(z)]).astype(np.float32)
    md = lambda frame: {'dates': frame.index, **{k: frame[c].to_numpy() for k, c in MARKET_DATA_COLS.items()}}   # noqa: E731
    return {'states_train': states[:len(train_df)], 'states_test': states[len(train_df):], 'md_train': md(train_df), 'md_test': md(test_df),
            'state_size': states.shape[1] + func_lib.N_BOOK_FEATURES, 'train': (train_df.index[0], train_df.index[-1]),
            'test': (test_df.index[0], test_df.index[-1]), 'test_close': test_df['Close'], 'test_rf': test_df['rf']}


def describe(equity: pd.Series, trades: pd.DataFrame, rf: Optional[pd.Series] = None) -> dict:
    """Total return, Sharpe ratio, worst fall, trade count and the share of trades in each position type.
    The Sharpe ratio subtracts a risk-free rate only if `rf` is given. Version 1 subtracted none, and
    the experiment follows it so the figures can be set beside version 1's."""
    r = equity.pct_change().dropna()
    excess = r - (0.0 if rf is None else rf.reindex(r.index).fillna(0) / TRADING_DAYS)
    sd = r.std()
    out = {'total_return': float(equity.iloc[-1] / equity.iloc[0] - 1), 'vol': float(sd * np.sqrt(TRADING_DAYS)),
           'sharpe': float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0,
           'max_drawdown': float(-(equity / equity.cummax() - 1).min()), 'trades': int(len(trades))}
    for name in ('Long Call', 'Long Put', 'Short Call', 'Short Put'):
        out['share ' + name.lower()] = float((trades['Position'] == name).mean()) if len(trades) else 0.0
    return out


def run_seed(seed: int, prep: dict, keep_equity: bool = True) -> dict:
    """Train from `seed` for EPISODES episodes; after each, test that network with exploration off."""
    import keras
    keras.utils.set_random_seed(seed)
    keras.utils.disable_interactive_logging()
    agent = func_lib.Agent(state_size=prep['state_size'], action_size=len(func_lib.OPTION_ACTIONS), **AGENT_PARAMS)
    out = {'seed': seed, 'episodes': {}}
    with tempfile.TemporaryDirectory() as tmp:
        for e in range(1, EPISODES + 1):
            func_lib.run_options_episode(prep['states_train'], prep['md_train'], OPTION_CFG, agent=agent, train=True,
                                         batch_size=BATCH_SIZE, train_every=TRAIN_EVERY, desc=f'seed {seed} episode {e}')
            path = os.path.join(tmp, f'ep{e}.keras')
            agent.model.save(path)
            tester = func_lib.Agent(state_size=prep['state_size'], model_path=path, test_mode=True, action_size=len(func_lib.OPTION_ACTIONS))
            res = func_lib.run_options_episode(prep['states_test'], prep['md_test'], OPTION_CFG, agent=tester, desc=f'seed {seed} test {e}')
            row = describe(res['equity'], res['trades'])
            if keep_equity:
                row['equity'] = [round(float(v), 2) for v in res['equity']]
            out['episodes'][str(e)] = row
    return out


def rule_and_random(prep: dict, random_seeds=range(100)) -> dict:
    """Version 1's two benchmarks on the test period: the GBM-edge rule, and a random policy from many seeds."""
    md = prep['md_test']

    def gbm_edge_rule(t, state):
        scores = {1: md['call_edge'][t] - EDGE_THRESHOLD, 2: md['put_edge'][t] - EDGE_THRESHOLD,
                  3: -md['call_edge'][t] - SELL_EDGE_THRESHOLD, 4: -md['put_edge'][t] - SELL_EDGE_THRESHOLD}
        action, score = max(scores.items(), key=lambda kv: kv[1])
        return action if score > 0 else 0

    rule = func_lib.run_options_episode(prep['states_test'], md, OPTION_CFG, policy=gbm_edge_rule, desc='rule')
    randoms = []
    for s in random_seeds:
        rng = np.random.default_rng(s)
        res = func_lib.run_options_episode(prep['states_test'], md, OPTION_CFG, policy=lambda t, state: int(rng.integers(len(func_lib.OPTION_ACTIONS))), desc=f'random {s}')
        randoms.append(describe(res['equity'], res['trades']))
    spy = prep['test_close'] / prep['test_close'].iloc[0] * OPTION_CFG['capital']
    return {'rule': describe(rule['equity'], rule['trades']), 'random': randoms,
            'spy': describe(spy, pd.DataFrame({'Position': []}))}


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


def run_seed_from_snapshot(seed: int) -> dict:
    """run_seed with the features rebuilt inside the call, so it can be mapped over worker processes."""
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    devnull = os.open(os.devnull, os.O_WRONLY)          # a worker's progress lines and TensorFlow notices are not results
    os.dup2(devnull, 2)
    return run_seed(seed, prepare(options_features()))
