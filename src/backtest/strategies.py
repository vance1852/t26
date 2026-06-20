import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod


class BaseStrategy(ABC):
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.params = kwargs.copy()

    def initialize(self, prices: pd.DataFrame, assets: List[str]):
        self.prices = prices
        self.assets = assets
        self.last_rebalance_date = None
        self._init_strategy()

    def _init_strategy(self):
        pass

    @abstractmethod
    def on_day(
        self,
        day_index: int,
        date: pd.Timestamp,
        current_prices: pd.Series,
        historical_prices: pd.DataFrame,
        positions: Dict[str, Any],
        cash: float,
    ) -> List[Dict]:
        pass

    def get_params(self) -> Dict[str, Any]:
        return self.params.copy()

    def _calculate_total_value(
        self, current_prices: pd.Series, positions: Dict[str, Any], cash: float
    ) -> float:
        total = cash
        for asset in self.assets:
            total += positions[asset].shares * current_prices[asset]
        return total

    def _get_target_weights(self, *args, **kwargs) -> Dict[str, float]:
        raise NotImplementedError

    def _rebalance_to_weights(
        self,
        target_weights: Dict[str, float],
        current_prices: pd.Series,
        positions: Dict[str, Any],
        cash: float,
        date: pd.Timestamp,
    ) -> List[Dict]:
        total_value = self._calculate_total_value(current_prices, positions, cash)
        actions = []

        current_values = {}
        for asset in self.assets:
            current_values[asset] = positions[asset].shares * current_prices[asset]

        current_weights = {}
        if total_value > 0:
            for asset in self.assets:
                current_weights[asset] = current_values[asset] / total_value
        else:
            for asset in self.assets:
                current_weights[asset] = 0.0

        for asset in self.assets:
            target_value = total_value * target_weights.get(asset, 0)
            current_value = current_values[asset]
            diff_value = target_value - current_value

            if abs(diff_value) > 0.01:
                price = current_prices[asset]
                shares = diff_value / price
                if shares > 0:
                    actions.append({
                        'type': 'buy',
                        'asset': asset,
                        'shares': shares,
                    })
                elif shares < 0:
                    actions.append({
                        'type': 'sell',
                        'asset': asset,
                        'shares': -shares,
                    })

        return sorted(actions, key=lambda x: x['type'] == 'buy')


class FixedWeightDCA(BaseStrategy):
    def __init__(self, weights: Dict[str, float], **kwargs):
        super().__init__(name="固定权重定投", **kwargs)
        self.target_weights = weights.copy()
        self.params['weights'] = weights.copy()
        self._validate_weights()

    def _validate_weights(self):
        total = sum(self.target_weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1, got {total}")

    def on_day(
        self,
        day_index: int,
        date: pd.Timestamp,
        current_prices: pd.Series,
        historical_prices: pd.DataFrame,
        positions: Dict[str, Any],
        cash: float,
    ) -> List[Dict]:
        actions = []

        if cash > 1.0:
            for asset in self.assets:
                weight = self.target_weights.get(asset, 0)
                if weight > 0:
                    invest_amount = cash * weight
                    actions.append({
                        'type': 'buy',
                        'asset': asset,
                        'amount': invest_amount,
                    })

        return actions


class TargetWeightRebalance(BaseStrategy):
    def __init__(
        self,
        weights: Dict[str, float],
        rebalance_threshold: float = 0.05,
        rebalance_freq: str = 'monthly',
        **kwargs,
    ):
        super().__init__(name="目标权重再平衡", **kwargs)
        self.target_weights = weights.copy()
        self.rebalance_threshold = rebalance_threshold
        self.rebalance_freq = rebalance_freq
        self.params['weights'] = weights.copy()
        self.params['rebalance_threshold'] = rebalance_threshold
        self.params['rebalance_freq'] = rebalance_freq
        self._validate_weights()
        self.last_month = None

    def _validate_weights(self):
        total = sum(self.target_weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1, got {total}")

    def _should_rebalance(self, date: pd.Timestamp, current_weights: Dict[str, float]) -> bool:
        max_deviation = max(
            abs(current_weights.get(asset, 0) - self.target_weights.get(asset, 0))
            for asset in self.assets
        )
        return max_deviation >= self.rebalance_threshold

    def on_day(
        self,
        day_index: int,
        date: pd.Timestamp,
        current_prices: pd.Series,
        historical_prices: pd.DataFrame,
        positions: Dict[str, Any],
        cash: float,
    ) -> List[Dict]:
        actions = []

        if cash > 1.0:
            for asset in self.assets:
                weight = self.target_weights.get(asset, 0)
                if weight > 0:
                    invest_amount = cash * weight
                    actions.append({
                        'type': 'buy',
                        'asset': asset,
                        'amount': invest_amount,
                    })

        total_value = self._calculate_total_value(current_prices, positions, cash)
        current_weights = {}
        if total_value > 0:
            for asset in self.assets:
                current_weights[asset] = positions[asset].shares * current_prices[asset] / total_value

        is_new_month = self.last_month != date.month
        self.last_month = date.month

        if is_new_month and self._should_rebalance(date, current_weights):
            rebalance_actions = self._rebalance_to_weights(
                self.target_weights, current_prices, positions, cash, date
            )
            actions.extend(rebalance_actions)

        return actions


class MovingAverageTiming(BaseStrategy):
    def __init__(
        self,
        weights: Dict[str, float],
        ma_period: int = 200,
        risk_asset: str = 'gold',
        safe_asset: str = 'bond',
        **kwargs,
    ):
        super().__init__(name="均线择时", **kwargs)
        self.base_weights = weights.copy()
        self.ma_period = ma_period
        self.risk_asset = risk_asset
        self.safe_asset = safe_asset
        self.params['ma_period'] = ma_period
        self.params['risk_asset'] = risk_asset
        self.params['safe_asset'] = safe_asset
        self.params['base_weights'] = weights.copy()
        self.last_month = None

    def _get_current_weights(self, historical_prices: pd.DataFrame) -> Dict[str, float]:
        if len(historical_prices) < self.ma_period:
            return self.base_weights.copy()

        price = historical_prices[self.risk_asset].iloc[-1]
        ma = historical_prices[self.risk_asset].iloc[-self.ma_period:].mean()

        weights = self.base_weights.copy()

        if price < ma:
            risk_weight = weights.get(self.risk_asset, 0)
            weights[self.risk_asset] = 0
            weights[self.safe_asset] = weights.get(self.safe_asset, 0) + risk_weight

        return weights

    def on_day(
        self,
        day_index: int,
        date: pd.Timestamp,
        current_prices: pd.Series,
        historical_prices: pd.DataFrame,
        positions: Dict[str, Any],
        cash: float,
    ) -> List[Dict]:
        actions = []
        target_weights = self._get_current_weights(historical_prices)

        if cash > 1.0:
            for asset in self.assets:
                weight = target_weights.get(asset, 0)
                if weight > 0:
                    invest_amount = cash * weight
                    actions.append({
                        'type': 'buy',
                        'asset': asset,
                        'amount': invest_amount,
                    })

        is_new_month = self.last_month != date.month
        self.last_month = date.month

        if is_new_month and day_index >= self.ma_period:
            total_value = self._calculate_total_value(current_prices, positions, cash)
            current_weights = {}
            if total_value > 0:
                for asset in self.assets:
                    current_weights[asset] = positions[asset].shares * current_prices[asset] / total_value

            max_deviation = max(
                abs(current_weights.get(asset, 0) - target_weights.get(asset, 0))
                for asset in self.assets
            )

            if max_deviation >= 0.05:
                rebalance_actions = self._rebalance_to_weights(
                    target_weights, current_prices, positions, cash, date
                )
                actions.extend(rebalance_actions)

        return actions


class RiskParity(BaseStrategy):
    def __init__(
        self,
        lookback_period: int = 60,
        rebalance_freq: str = 'monthly',
        **kwargs,
    ):
        super().__init__(name="风险平价", **kwargs)
        self.lookback_period = lookback_period
        self.rebalance_freq = rebalance_freq
        self.params['lookback_period'] = lookback_period
        self.params['rebalance_freq'] = rebalance_freq
        self.last_month = None
        self.current_weights = None

    def _calculate_vol_weights(self, historical_prices: pd.DataFrame) -> Dict[str, float]:
        if len(historical_prices) < self.lookback_period:
            n = len(self.assets)
            return {asset: 1.0 / n for asset in self.assets}

        recent = historical_prices.iloc[-self.lookback_period:]
        returns = recent.pct_change().dropna()

        vols = returns.std() * np.sqrt(252)
        inv_vols = 1 / vols

        total_inv_vol = inv_vols.sum()
        weights = (inv_vols / total_inv_vol).to_dict()

        return weights

    def on_day(
        self,
        day_index: int,
        date: pd.Timestamp,
        current_prices: pd.Series,
        historical_prices: pd.DataFrame,
        positions: Dict[str, Any],
        cash: float,
    ) -> List[Dict]:
        actions = []

        target_weights = self._calculate_vol_weights(historical_prices)
        self.current_weights = target_weights

        if cash > 1.0:
            for asset in self.assets:
                weight = target_weights.get(asset, 0)
                if weight > 0:
                    invest_amount = cash * weight
                    actions.append({
                        'type': 'buy',
                        'asset': asset,
                        'amount': invest_amount,
                    })

        is_new_month = self.last_month != date.month
        self.last_month = date.month

        if is_new_month and day_index >= self.lookback_period:
            total_value = self._calculate_total_value(current_prices, positions, cash)
            current_weights = {}
            if total_value > 0:
                for asset in self.assets:
                    current_weights[asset] = positions[asset].shares * current_prices[asset] / total_value

            max_deviation = max(
                abs(current_weights.get(asset, 0) - target_weights.get(asset, 0))
                for asset in self.assets
            )

            if max_deviation >= 0.02:
                rebalance_actions = self._rebalance_to_weights(
                    target_weights, current_prices, positions, cash, date
                )
                actions.extend(rebalance_actions)

        return actions
