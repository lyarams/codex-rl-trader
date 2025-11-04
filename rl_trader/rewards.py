"""Reward shaping utilities centred on the Sortino ratio."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, Optional

import numpy as np

from .config import RewardConfig


def sortino_ratio(
    returns: Iterable[float],
    target: float = 0.0,
    epsilon: float = 1e-8,
) -> float:
    """Compute the Sortino ratio of a return series."""

    arr = np.asarray(list(returns), dtype=np.float64)
    if arr.size == 0:
        return 0.0

    downside = arr[arr < target] - target
    downside_squared = np.square(downside)
    downside_deviation = math.sqrt(downside_squared.mean()) if downside_squared.size else epsilon

    excess_mean = arr.mean() - target
    return excess_mean / max(downside_deviation, epsilon)


@dataclass
class SortinoRewardTracker:
    """Track incremental reward based on Sortino-ratio improvements."""

    config: RewardConfig
    epsilon: float = 1e-8

    def __post_init__(self) -> None:
        self._returns: Deque[float]
        self.reset()

    def reset(self) -> None:
        """Reset the internal buffers."""

        window = self.config.window
        self._returns = deque(maxlen=window if window and window > 0 else None)
        self._last_sortino = 0.0
        self._steps = 0
        self._flat_streak = 0
        self._prev_drawdown = 0.0

    def step(
        self,
        realised_return: float,
        equity_return: float = 0.0,
        btc_return: float = 0.0,
        drawdown: float = 0.0,
        trades_executed: int = 0,
        flat_position: bool = False,
        position_active: bool = False,
    ) -> float:
        """Update tracker with new realised return and compute reward."""

        self._steps += 1
        self._returns.append(realised_return)

        # Track incremental drawdown for penalty application later.
        drawdown = max(drawdown, 0.0)
        drawdown_delta = max(drawdown - getattr(self, "_prev_drawdown", 0.0), 0.0)
        self._prev_drawdown = drawdown

        if flat_position:
            self._flat_streak += 1
        else:
            self._flat_streak = 0

        # Base components: equity denominated in USD and BTC-equivalent terms.
        eq_clip = self.config.equity_clip
        if eq_clip is not None and eq_clip > 0:
            equity_return = float(np.clip(equity_return, -eq_clip, eq_clip))
            btc_return = float(np.clip(btc_return, -eq_clip, eq_clip))

        reward = (
            self.config.equity_weight * equity_return
            + self.config.btc_balance_weight * btc_return
        )

        position_reward = self.config.position_reward

        # Volatility-aware adjustment: reduce reward or position incentive if realised volatility > target.
        if self.config.volatility_target and len(self._returns) > 1:
            realised_vol = float(np.std(self._returns))
            excess_vol = realised_vol - self.config.volatility_target
            if excess_vol > 0:
                reward -= self.config.volatility_scale * excess_vol
                position_reward = max(
                    0.0,
                    position_reward - self.config.volatility_position_scaler * excess_vol,
                )

        if position_reward and position_active:
            reward += position_reward

        # Downside penalty on realised return.
        if self.config.downside_penalty and realised_return < 0:
            reward -= self.config.downside_penalty * abs(realised_return)

        sortino_component = 0.0
        if len(self._returns) >= self.config.min_periods:
            sortino = sortino_ratio(
                self._returns, target=self.config.target_return, epsilon=self.epsilon
            )
            sortino_delta = sortino - self._last_sortino
            self._last_sortino = sortino

            activation = 1.0
            if self.config.warmup_steps > 0:
                progress = (self._steps - self.config.min_periods) / max(
                    float(self.config.warmup_steps), 1.0
                )
                activation = float(np.clip(progress, 0.0, 1.0))

            positive_bonus = 0.0
            if sortino > self.config.sortino_floor:
                positive_bonus = (sortino - self.config.sortino_floor) * self.config.sortino_positive_bonus

            sortino_component = activation * (sortino_delta + positive_bonus)

        reward += self.config.sortino_weight * sortino_component
        reward -= trades_executed * self.config.trade_penalty

        if self.config.drawdown_penalty:
            reward -= self.config.drawdown_penalty * drawdown_delta

        if self.config.flat_penalty and self._flat_streak > self.config.min_periods:
            reward -= self.config.flat_penalty

        if self.config.clip_reward is not None:
            reward = float(np.clip(reward, -self.config.clip_reward, self.config.clip_reward))

        return reward

    @property
    def returns(self) -> np.ndarray:
        return np.asarray(self._returns)

    @property
    def last_sortino(self) -> float:
        return self._last_sortino
