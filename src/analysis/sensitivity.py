import numpy as np
import pandas as pd
from typing import Dict, List, Any, Callable, Tuple
from ..backtest.engine import BacktestEngine
from ..backtest.strategies import BaseStrategy


def parameter_sensitivity(
    prices: pd.DataFrame,
    strategy_class: type,
    param_name: str,
    param_values: List[Any],
    base_params: Dict[str, Any] = None,
    engine_kwargs: Dict[str, Any] = None,
) -> pd.DataFrame:
    if base_params is None:
        base_params = {}
    if engine_kwargs is None:
        engine_kwargs = {}

    results = []

    for value in param_values:
        params = base_params.copy()
        params[param_name] = value

        strategy = strategy_class(**params)
        engine = BacktestEngine(prices, **engine_kwargs)
        result = engine.run(strategy)

        from .metrics import calculate_metrics
        metrics = calculate_metrics(result.nav, unit_nav=result.unit_nav)
        metrics[param_name] = value
        metrics['策略'] = strategy.name
        results.append(metrics)

    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.set_index(param_name)
    return df


def two_dim_sensitivity(
    prices: pd.DataFrame,
    strategy_class: type,
    param1_name: str,
    param1_values: List[Any],
    param2_name: str,
    param2_values: List[Any],
    metric_name: str = '夏普比率',
    base_params: Dict[str, Any] = None,
    engine_kwargs: Dict[str, Any] = None,
) -> pd.DataFrame:
    if base_params is None:
        base_params = {}
    if engine_kwargs is None:
        engine_kwargs = {}

    results = pd.DataFrame(
        index=param1_values,
        columns=param2_values,
        dtype=float,
    )

    from .metrics import calculate_metrics

    for p1 in param1_values:
        for p2 in param2_values:
            params = base_params.copy()
            params[param1_name] = p1
            params[param2_name] = p2

            strategy = strategy_class(**params)
            engine = BacktestEngine(prices, **engine_kwargs)
            result = engine.run(strategy)
            metrics = calculate_metrics(result.nav, unit_nav=result.unit_nav)
            results.loc[p1, p2] = metrics.get(metric_name, 0)

    results.index.name = param1_name
    results.columns.name = param2_name
    return results


def rebalance_threshold_sensitivity(
    prices: pd.DataFrame,
    weights: Dict[str, float],
    thresholds: List[float] = None,
    engine_kwargs: Dict[str, Any] = None,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2]

    from ..backtest.strategies import TargetWeightRebalance

    return parameter_sensitivity(
        prices=prices,
        strategy_class=TargetWeightRebalance,
        param_name='rebalance_threshold',
        param_values=thresholds,
        base_params={'weights': weights},
        engine_kwargs=engine_kwargs,
    )


def ma_period_sensitivity(
    prices: pd.DataFrame,
    weights: Dict[str, float],
    ma_periods: List[int] = None,
    risk_asset: str = 'gold',
    safe_asset: str = 'bond',
    engine_kwargs: Dict[str, Any] = None,
) -> pd.DataFrame:
    if ma_periods is None:
        ma_periods = [20, 30, 50, 60, 100, 120, 150, 200, 250]

    from ..backtest.strategies import MovingAverageTiming

    return parameter_sensitivity(
        prices=prices,
        strategy_class=MovingAverageTiming,
        param_name='ma_period',
        param_values=ma_periods,
        base_params={
            'weights': weights,
            'risk_asset': risk_asset,
            'safe_asset': safe_asset,
        },
        engine_kwargs=engine_kwargs,
    )


def risk_parity_lookback_sensitivity(
    prices: pd.DataFrame,
    lookback_periods: List[int] = None,
    engine_kwargs: Dict[str, Any] = None,
) -> pd.DataFrame:
    if lookback_periods is None:
        lookback_periods = [10, 20, 30, 60, 90, 120, 180, 252]

    from ..backtest.strategies import RiskParity

    return parameter_sensitivity(
        prices=prices,
        strategy_class=RiskParity,
        param_name='lookback_period',
        param_values=lookback_periods,
        base_params={},
        engine_kwargs=engine_kwargs,
    )
