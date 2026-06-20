import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


def calculate_metrics(
    nav: pd.Series,
    unit_nav: pd.Series = None,
    total_invested: float = None,
    risk_free_rate: float = 0.02,
) -> Dict[str, float]:
    if len(nav) < 2:
        return {}

    if unit_nav is not None:
        price_series = unit_nav
    else:
        price_series = nav

    daily_returns = price_series.pct_change().dropna()

    if len(daily_returns) == 0:
        return {}

    total_return = price_series.iloc[-1] / price_series.iloc[0] - 1

    n_years = len(price_series) / 252
    annualized_return = (1 + total_return) ** (1 / n_years) - 1

    annualized_vol = daily_returns.std() * np.sqrt(252)

    sharpe_ratio = (annualized_return - risk_free_rate) / annualized_vol if annualized_vol > 0 else 0

    drawdowns = _calculate_drawdown_series(price_series)
    max_drawdown = drawdowns.min()

    calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

    win_rate = (daily_returns > 0).sum() / len(daily_returns)

    avg_win = daily_returns[daily_returns > 0].mean() if (daily_returns > 0).any() else 0
    avg_loss = daily_returns[daily_returns < 0].mean() if (daily_returns < 0).any() else 0
    profit_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0

    metrics = {
        '总收益率': total_return,
        '年化收益': annualized_return,
        '年化波动': annualized_vol,
        '夏普比率': sharpe_ratio,
        '最大回撤': max_drawdown,
        '卡玛比率': calmar_ratio,
        '日胜率': win_rate,
        '盈亏比': profit_loss_ratio,
        '平均日收益': daily_returns.mean(),
        '累计天数': len(price_series),
    }

    if total_invested is not None and unit_nav is not None:
        final_value = nav.iloc[-1]
        total_profit = final_value - total_invested
        metrics['总投入'] = total_invested
        metrics['最终资产'] = final_value
        metrics['总盈利'] = total_profit
        metrics['成本收益率'] = total_profit / total_invested if total_invested > 0 else 0

    return metrics


def _calculate_drawdown_series(nav: pd.Series) -> pd.Series:
    peak = nav.expanding().max()
    drawdown = nav / peak - 1
    return drawdown


def calculate_drawdowns(nav: pd.Series, min_duration: int = 5) -> pd.DataFrame:
    drawdown = _calculate_drawdown_series(nav)

    drawdown_periods = []
    in_drawdown = False
    peak_idx = 0
    start_idx = 0

    for i in range(1, len(nav)):
        if not in_drawdown:
            if drawdown.iloc[i] < -0.001:
                in_drawdown = True
                peak_idx = i - 1
                start_idx = i
        else:
            if nav.iloc[i] >= nav.iloc[peak_idx]:
                in_drawdown = False
                end_idx = i
                duration = end_idx - start_idx + 1
                if duration >= min_duration:
                    trough_idx = drawdown.iloc[start_idx:end_idx + 1].idxmin()
                    max_dd = drawdown.iloc[start_idx:end_idx + 1].min()
                    recovery_days = end_idx - trough_idx
                    drawdown_periods.append({
                        '开始日期': nav.index[start_idx],
                        '峰值日期': nav.index[peak_idx],
                        '谷底日期': trough_idx,
                        '恢复日期': nav.index[end_idx],
                        '最大回撤': max_dd,
                        '回撤天数': trough_idx - nav.index[peak_idx],
                        '恢复天数': recovery_days,
                        '总天数': duration,
                    })

    if in_drawdown:
        end_idx = len(nav) - 1
        duration = end_idx - start_idx + 1
        if duration >= min_duration:
            trough_idx = drawdown.iloc[start_idx:end_idx + 1].idxmin()
            max_dd = drawdown.iloc[start_idx:end_idx + 1].min()
            drawdown_periods.append({
                '开始日期': nav.index[start_idx],
                '峰值日期': nav.index[peak_idx],
                '谷底日期': trough_idx,
                '恢复日期': None,
                '最大回撤': max_dd,
                '回撤天数': (trough_idx - nav.index[peak_idx]).days if hasattr(trough_idx, 'days') else 0,
                '恢复天数': None,
                '总天数': duration,
            })

    if len(drawdown_periods) > 0:
        df = pd.DataFrame(drawdown_periods)
        df = df.sort_values('最大回撤').reset_index(drop=True)
        return df
    else:
        return pd.DataFrame()


def contribution_decomposition(
    positions: pd.DataFrame,
    prices: pd.DataFrame,
    weights: pd.DataFrame,
) -> pd.DataFrame:
    assets = prices.columns.tolist()

    daily_value = pd.DataFrame(index=prices.index)
    for asset in assets:
        daily_value[asset] = positions[asset] * prices[asset]

    total_value = daily_value.sum(axis=1)
    total_value = total_value.replace(0, np.nan)

    asset_returns = prices.pct_change()

    weighted_returns = pd.DataFrame(index=prices.index)
    for asset in assets:
        weighted_returns[asset] = weights[asset] * asset_returns[asset]

    weighted_returns = weighted_returns.dropna()

    total_return_contrib = weighted_returns.sum()

    contrib_df = pd.DataFrame({
        '累计收益贡献': total_return_contrib,
        '平均权重': weights.mean(),
    })

    total_contrib = total_return_contrib.sum()
    if total_contrib != 0:
        contrib_df['收益贡献占比'] = total_return_contrib / total_contrib
    else:
        contrib_df['收益贡献占比'] = 0

    return contrib_df


def calculate_dca_metrics(
    nav: pd.Series,
    total_invested: float,
) -> Dict[str, float]:
    final_value = nav.iloc[-1]
    total_return = final_value / total_invested - 1

    n_years = len(nav) / 252
    annualized_return = (1 + total_return) ** (1 / n_years) - 1

    avg_cost = total_invested / (final_value / nav.iloc[0]) if final_value > 0 else 0

    metrics = {
        '总投入': total_invested,
        '最终净值': final_value,
        '总收益率(定投)': total_return,
        '年化收益(定投)': annualized_return,
    }

    return metrics


def compare_strategies(results: dict) -> pd.DataFrame:
    all_metrics = []

    for name, result in results.items():
        metrics = calculate_metrics(
            result.nav,
            unit_nav=result.unit_nav if hasattr(result, 'unit_nav') else None,
            total_invested=result.total_invested if hasattr(result, 'total_invested') else None,
        )
        metrics['策略'] = name
        all_metrics.append(metrics)

    df = pd.DataFrame(all_metrics)
    df = df.set_index('策略')

    return df
