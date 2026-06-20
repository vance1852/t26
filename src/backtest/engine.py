import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field


@dataclass
class Position:
    shares: float = 0.0
    avg_cost: float = 0.0
    total_cost: float = 0.0


@dataclass
class BacktestResult:
    name: str
    prices: pd.DataFrame
    nav: pd.Series
    unit_nav: pd.Series
    shares: pd.Series
    cash: pd.Series
    positions: pd.DataFrame
    weights: pd.DataFrame
    trades: List[Dict]
    total_invested: float
    total_cost: float
    transaction_costs: float
    strategy_params: Dict[str, Any] = field(default_factory=dict)


class BacktestEngine:
    def __init__(
        self,
        prices: pd.DataFrame,
        initial_cash: float = 10000.0,
        transaction_cost_rate: float = 0.001,
        monthly_contribution: float = 1000.0,
        contribution_day: int = 1,
    ):
        self.prices = prices.copy()
        self.assets = list(prices.columns)
        self.dates = prices.index
        self.initial_cash = initial_cash
        self.transaction_cost_rate = transaction_cost_rate
        self.monthly_contribution = monthly_contribution
        self.contribution_day = contribution_day

        self._validate_inputs()

    def _validate_inputs(self):
        if self.prices.isnull().any().any():
            raise ValueError("Price data contains NaN values")
        if (self.prices <= 0).any().any():
            raise ValueError("Price data contains non-positive values")
        if self.monthly_contribution < 0:
            raise ValueError("Monthly contribution must be non-negative")
        if self.transaction_cost_rate < 0:
            raise ValueError("Transaction cost rate must be non-negative")

    def run(self, strategy) -> BacktestResult:
        n_days = len(self.dates)
        n_assets = len(self.assets)

        nav_series = pd.Series(index=self.dates, dtype=float)
        unit_nav_series = pd.Series(index=self.dates, dtype=float)
        shares_series = pd.Series(index=self.dates, dtype=float)
        cash_series = pd.Series(index=self.dates, dtype=float)
        positions_df = pd.DataFrame(
            index=self.dates, columns=self.assets, dtype=float
        )
        weights_df = pd.DataFrame(
            index=self.dates, columns=self.assets, dtype=float
        )

        positions = {asset: Position() for asset in self.assets}
        cash = self.initial_cash
        trades = []
        total_invested = self.initial_cash
        total_transaction_costs = 0.0

        total_shares = self.initial_cash / 1.0
        unit_nav = 1.0

        last_month = None

        strategy.initialize(self.prices, self.assets)

        for i, date in enumerate(self.dates):
            current_prices = self.prices.iloc[i]
            current_month = date.month
            current_year = date.year

            if (last_month is None or current_month != last_month) and date.day >= self.contribution_day:
                if self.monthly_contribution > 0:
                    new_shares = self.monthly_contribution / unit_nav if unit_nav > 0 else self.monthly_contribution
                    total_shares += new_shares
                    cash += self.monthly_contribution
                    total_invested += self.monthly_contribution
                    trades.append({
                        'date': date,
                        'type': 'contribution',
                        'amount': self.monthly_contribution,
                        'shares': new_shares,
                        'unit_nav': unit_nav,
                    })
                last_month = current_month

            historical_prices = self.prices.iloc[:i + 1]

            actions = strategy.on_day(i, date, current_prices, historical_prices, positions, cash)

            if actions:
                for action in actions:
                    asset = action['asset']
                    action_type = action['type']
                    if action_type == 'buy':
                        amount = action.get('amount', 0)
                        shares = action.get('shares')
                        if shares is None and amount > 0:
                            price = current_prices[asset]
                            cost = amount * self.transaction_cost_rate
                            invest_amount = amount - cost
                            shares = invest_amount / price
                        if shares and shares > 0:
                            price = current_prices[asset]
                            trade_value = shares * price
                            cost = trade_value * self.transaction_cost_rate
                            total_cost = trade_value + cost
                            if cash >= total_cost:
                                pos = positions[asset]
                                old_total = pos.shares * pos.avg_cost
                                new_total = old_total + trade_value
                                pos.shares += shares
                                pos.avg_cost = new_total / pos.shares if pos.shares > 0 else 0
                                pos.total_cost += trade_value
                                cash -= total_cost
                                total_transaction_costs += cost
                                trades.append({
                                    'date': date,
                                    'type': 'buy',
                                    'asset': asset,
                                    'shares': shares,
                                    'price': price,
                                    'value': trade_value,
                                    'cost': cost,
                                })
                    elif action_type == 'sell':
                        shares = action.get('shares', 0)
                        if shares and shares > 0:
                            pos = positions[asset]
                            if shares > pos.shares:
                                shares = pos.shares
                            if shares > 0:
                                price = current_prices[asset]
                                trade_value = shares * price
                                cost = trade_value * self.transaction_cost_rate
                                cash += trade_value - cost
                                pos.shares -= shares
                                pos.total_cost -= shares * pos.avg_cost
                                if pos.shares == 0:
                                    pos.avg_cost = 0
                                    pos.total_cost = 0
                                total_transaction_costs += cost
                                trades.append({
                                    'date': date,
                                    'type': 'sell',
                                    'asset': asset,
                                    'shares': shares,
                                    'price': price,
                                    'value': trade_value,
                                    'cost': cost,
                                })
                    elif action_type == 'target_weight':
                        pass

            total_value = cash
            for asset in self.assets:
                total_value += positions[asset].shares * current_prices[asset]

            unit_nav = total_value / total_shares if total_shares > 0 else 0

            nav_series.iloc[i] = total_value
            unit_nav_series.iloc[i] = unit_nav
            shares_series.iloc[i] = total_shares
            cash_series.iloc[i] = cash
            for asset in self.assets:
                positions_df.loc[date, asset] = positions[asset].shares
                if total_value > 0:
                    weights_df.loc[date, asset] = (
                        positions[asset].shares * current_prices[asset]
                    ) / total_value
                else:
                    weights_df.loc[date, asset] = 0.0

        result = BacktestResult(
            name=strategy.name,
            prices=self.prices,
            nav=nav_series,
            unit_nav=unit_nav_series,
            shares=shares_series,
            cash=cash_series,
            positions=positions_df,
            weights=weights_df,
            trades=trades,
            total_invested=total_invested,
            total_cost=total_invested,
            transaction_costs=total_transaction_costs,
            strategy_params=strategy.get_params(),
        )

        return result
