import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.backtest.engine import BacktestEngine
from src.backtest.strategies import (
    FixedWeightDCA,
    TargetWeightRebalance,
    MovingAverageTiming,
    RiskParity,
)
from src.analysis.metrics import calculate_metrics, compare_strategies

prices = pd.read_csv('data/prices.csv', index_col=0, parse_dates=True)
print(f"Loaded {len(prices)} trading days")
print(f"Assets: {list(prices.columns)}")
print()

weights = {'gold': 0.3, 'silver': 0.2, 'bond': 0.35, 'cash': 0.15}

engine_kwargs = {
    'initial_cash': 10000,
    'monthly_contribution': 2000,
    'transaction_cost_rate': 0.001,
}

strategies = {
    '固定权重定投': FixedWeightDCA(weights=weights),
    '目标权重再平衡': TargetWeightRebalance(weights=weights, rebalance_threshold=0.05),
    '均线择时': MovingAverageTiming(weights=weights, ma_period=120, risk_asset='gold', safe_asset='bond'),
    '风险平价': RiskParity(lookback_period=60),
}

results = {}
for name, strategy in strategies.items():
    print(f"Running {name}...")
    engine = BacktestEngine(prices, **engine_kwargs)
    result = engine.run(strategy)
    results[name] = result
    print(f"  Final NAV (total): {result.nav.iloc[-1]:.2f}")
    print(f"  Final unit NAV: {result.unit_nav.iloc[-1]:.4f}")
    print(f"  Total invested: {result.total_invested:.2f}")
    print(f"  Transaction costs: {result.transaction_costs:.2f}")
    print(f"  Number of trades: {len(result.trades)}")
    print()

print("Strategy comparison (based on unit NAV):")
df = compare_strategies(results)
print(df[['总收益率', '年化收益', '年化波动', '夏普比率', '最大回撤', '卡玛比率', '日胜率', '总投入', '最终资产', '总盈利']])
print()

print("Test passed!")
