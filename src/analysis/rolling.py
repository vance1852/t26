import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable
from .metrics import calculate_metrics


def rolling_analysis(
    nav: pd.Series,
    window: int = 252,
    step: int = 5,
    risk_free_rate: float = 0.02,
) -> pd.DataFrame:
    if len(nav) < window:
        return pd.DataFrame()

    results = []

    for start in range(0, len(nav) - window + 1, step):
        end = start + window
        window_nav = nav.iloc[start:end]
        metrics = calculate_metrics(window_nav, risk_free_rate)
        metrics['开始日期'] = nav.index[start]
        metrics['结束日期'] = nav.index[end - 1]
        results.append(metrics)

    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.set_index('开始日期')
    return df


def rolling_return(nav: pd.Series, window: int = 252) -> pd.Series:
    returns = nav.pct_change().dropna()
    rolling_ret = returns.rolling(window=window).apply(
        lambda x: (1 + x).prod() - 1, raw=True
    )
    return rolling_ret


def rolling_drawdown(nav: pd.Series, window: int = 252) -> pd.Series:
    def window_max_dd(series):
        s = pd.Series(series)
        peak = s.expanding().max()
        dd = s / peak - 1
        return dd.min()

    dd_series = nav.rolling(window=window).apply(window_max_dd, raw=True)
    return dd_series


def rolling_volatility(nav: pd.Series, window: int = 252) -> pd.Series:
    returns = nav.pct_change().dropna()
    vol = returns.rolling(window=window).std() * np.sqrt(252)
    return vol


def rolling_sharpe(nav: pd.Series, window: int = 252, risk_free_rate: float = 0.02) -> pd.Series:
    returns = nav.pct_change().dropna()
    rf_daily = risk_free_rate / 252

    def calc_sharpe(x):
        ann_ret = (1 + x).prod() ** (252 / len(x)) - 1
        ann_vol = x.std() * np.sqrt(252)
        if ann_vol == 0:
            return 0
        return (ann_ret - risk_free_rate) / ann_vol

    sharpe = returns.rolling(window=window).apply(calc_sharpe, raw=True)
    return sharpe
