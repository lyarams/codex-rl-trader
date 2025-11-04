"""Gymnasium-compatible trading environment with Sortino-based rewards."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from .config import RewardConfig, TradingConfig
from .rewards import SortinoRewardTracker


class TradingEnv(gym.Env):
    """Single-instrument trading environment."""

    metadata = {"render_modes": ["human"]}

    ACTION_HOLD = 0
    ACTION_OPEN_LONG = 1
    ACTION_CLOSE_LONG = 2
    ACTION_OPEN_SHORT = 3
    ACTION_CLOSE_SHORT = 4

    def __init__(
        self,
        data: pd.DataFrame,
        config: Optional[TradingConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()

        if data.empty:
            raise ValueError("`data` must contain at least one row.")

        self.config = config if config is not None else TradingConfig()
        self.reward_tracker = SortinoRewardTracker(config=replace(self.config.reward))
        self.rng = np.random.default_rng(seed)
        self.risk_config = self.config.risk

        if self.config.feature_columns:
            missing = set(self.config.feature_columns) - set(data.columns)
            if missing:
                raise ValueError(f"Missing feature columns: {missing}")
            self.feature_columns = list(self.config.feature_columns)
        else:
            excluded = {
                self.config.price_column,
                self.config.return_column,
            }
            self.feature_columns = [c for c in data.columns if c not in excluded]

        self.data = data.reset_index(drop=True)
        self._max_steps = len(self.data) - 1

        obs_dim = len(self.feature_columns) + 3  # add position, equity, unrealised

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(5)

        self._pointer = 0
        self._position = 0  # -1 short, 0 flat, 1 long
        self._entry_price = 0.0
        self._equity = self.config.initial_equity
        self._prev_equity = self._equity
        self._position_duration = 0
        self._last_price = self._price_at(self._pointer)
        self._episode_steps = 0
        self._trade_count = 0

        self.reset(seed=seed)

    # --------------------------------------------------------------------- utils
    def _price_at(self, idx: int) -> float:
        return float(self.data.loc[idx, self.config.price_column])

    def _return_at(self, idx: int) -> float:
        col = self.config.return_column
        if col not in self.data.columns:
            raise KeyError(f"Return column `{col}` is missing from data.")
        return float(self.data.loc[idx, col])

    def _current_features(self, idx: int) -> np.ndarray:
        return self.data.loc[idx, self.feature_columns].to_numpy(dtype=np.float32)

    def _get_observation(self) -> np.ndarray:
        features = self._current_features(self._pointer)
        unrealised_pct = (
            (self._last_price / self._entry_price - 1.0) * self._position
            if self._position != 0 and self._entry_price
            else 0.0
        )
        augmented = np.concatenate(
            (
                features,
                np.array(
                    [
                        self._position,
                        self._equity / self.config.initial_equity - 1.0,
                        unrealised_pct,
                    ],
                    dtype=np.float32,
                ),
            )
        )
        return augmented.astype(np.float32)

    def _execute_trade(self, action: int, price: float) -> int:
        """Execute trade side-effects and return number of trades executed."""

        trades = 0
        commission = self.config.commission
        slippage = self.config.slippage

        def apply_cost() -> None:
            cost_rate = commission + slippage
            self._equity *= max(1.0 - cost_rate, 0.0)

        if action == self.ACTION_OPEN_LONG:
            if self._position < 0:
                self._close_short(price)
                trades += 1
            if self._position == 0:
                self._open_long(price)
                apply_cost()
                trades += 1
        elif action == self.ACTION_CLOSE_LONG and self._position > 0:
            self._close_long(price)
            apply_cost()
            trades += 1
        elif action == self.ACTION_OPEN_SHORT:
            if self._position > 0:
                self._close_long(price)
                trades += 1
            if self._position == 0:
                self._open_short(price)
                apply_cost()
                trades += 1
        elif action == self.ACTION_CLOSE_SHORT and self._position < 0:
            self._close_short(price)
            apply_cost()
            trades += 1

        self._trade_count += trades
        return trades

    def _open_long(self, price: float) -> None:
        self._position = 1
        self._entry_price = price
        self._position_duration = 0

    def _open_short(self, price: float) -> None:
        self._position = -1
        self._entry_price = price
        self._position_duration = 0

    def _close_long(self, price: float) -> None:
        if self._position == 1:
            pct_change = price / self._entry_price - 1.0
            self._equity *= 1.0 + pct_change
        self._position = 0
        self._entry_price = 0.0
        self._position_duration = 0

    def _close_short(self, price: float) -> None:
        if self._position == -1:
            pct_change = self._entry_price / price - 1.0
            self._equity *= 1.0 + pct_change
        self._position = 0
        self._entry_price = 0.0
        self._position_duration = 0

    # ------------------------------------------------------------------ gym api
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        start_idx = 0
        if self.config.random_start and self._max_steps > self.config.reward.min_periods:
            max_start = self._max_steps - self.config.reward.min_periods
            start_idx = int(self.rng.integers(low=0, high=max_start))

        self._pointer = start_idx
        self._position = 0
        self._entry_price = 0.0
        self._equity = self.config.initial_equity
        self._prev_equity = self._equity
        self._peak_equity = self._equity
        self._position_duration = 0
        self._last_price = self._price_at(self._pointer)
        self._episode_steps = 0
        self._trade_count = 0
        self._cooldown = 0
        self.reward_tracker.reset()

        return self._get_observation(), {"start_index": self._pointer}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action} is not in action space.")

        terminated = False
        truncated = False
        info: Dict[str, Any] = {}

        current_price = self._price_at(self._pointer)

        if self.risk_config and self._cooldown > 0 and action in (
            self.ACTION_OPEN_LONG,
            self.ACTION_OPEN_SHORT,
        ):
            action = self.ACTION_HOLD

        trades = self._execute_trade(action, current_price)

        realised_return = 0.0
        if self._position != 0:
            step_return = self._return_at(self._pointer)
            realised_return = step_return * self._position
            self._equity *= 1.0 + realised_return
            self._position_duration += 1

        self._equity *= 1.0 - self.config.time_fee
        self._peak_equity = max(self._peak_equity, self._equity)

        drawdown = 0.0
        if self._peak_equity > 0:
            drawdown = 1.0 - self._equity / self._peak_equity
            drawdown = float(np.clip(drawdown, 0.0, 1.0))

        equity_return = 0.0
        if self._prev_equity > 0:
            equity_return = self._equity / self._prev_equity - 1.0

        prev_price = self._last_price if self._last_price else current_price
        prev_price = max(prev_price, 1e-8)
        current_price_safe = max(current_price, 1e-8)
        btc_prev = self._prev_equity / prev_price if prev_price else 0.0
        btc_curr = self._equity / current_price_safe if current_price_safe else 0.0
        if btc_prev > 0:
            btc_return = btc_curr / btc_prev - 1.0
        else:
            btc_return = 0.0

        risk_event = None
        vol_penalty = 0.0
        if self.risk_config:
            rc = self.risk_config
            if rc.max_drawdown_close and drawdown >= rc.max_drawdown_close and self._position != 0:
                if self._position == 1:
                    self._close_long(current_price)
                elif self._position == -1:
                    self._close_short(current_price)
                risk_event = "drawdown_stop"
                self._cooldown = max(self._cooldown, rc.cooldown_steps)
                realised_return = 0.0
            if (
                rc.max_position_steps
                and self._position != 0
                and self._position_duration >= rc.max_position_steps
            ):
                if self._position == 1:
                    self._close_long(current_price)
                elif self._position == -1:
                    self._close_short(current_price)
                risk_event = "duration_limit" if risk_event is None else f"{risk_event}|duration_limit"
                self._cooldown = max(self._cooldown, rc.cooldown_steps)
                realised_return = 0.0
            if rc.volatility_target and rc.volatility_window > 1 and self._position != 0:
                window = min(rc.volatility_window, len(self.reward_tracker.returns))
                if window > 1:
                    window_returns = self.reward_tracker.returns[-window:]
                    realised_vol = float(np.std(window_returns))
                    if realised_vol > rc.volatility_target and rc.exposure_penalty > 0:
                        vol_penalty = rc.exposure_penalty * (realised_vol - rc.volatility_target)
                        risk_event = "vol_penalty" if risk_event is None else f"{risk_event}|vol_penalty"
            if self._cooldown > 0:
                self._cooldown -= 1

        reward = self.reward_tracker.step(
            realised_return=realised_return,
            equity_return=equity_return,
            btc_return=btc_return,
            drawdown=drawdown,
            trades_executed=trades,
            flat_position=self._position == 0,
            position_active=self._position != 0,
        )
        if vol_penalty:
            reward -= vol_penalty

        self._prev_equity = self._equity
        self._pointer += 1
        self._episode_steps += 1

        if self._pointer >= self._max_steps:
            terminated = True

        if (
            self.config.maximum_position_duration
            and self._position_duration >= self.config.maximum_position_duration
        ):
            if self._position == 1:
                self._close_long(current_price)
            elif self._position == -1:
                self._close_short(current_price)
            terminated = True

        if self._pointer < len(self.data):
            self._last_price = self._price_at(self._pointer)

        info.update(
            {
                "equity": self._equity,
                "return": realised_return,
                "equity_return": equity_return,
                "btc_return": btc_return,
                "drawdown": drawdown,
                "vol_penalty": vol_penalty,
                "trades": trades,
                "position": self._position,
                "sortino": self.reward_tracker.last_sortino,
                "risk_event": risk_event,
            }
        )

        obs = self._get_observation()
        return obs, float(reward), terminated, truncated, info

    def render(self) -> None:
        print(
            f"step={self._episode_steps} pointer={self._pointer} pos={self._position} "
            f"equity={self._equity:.2f} sortino={self.reward_tracker.last_sortino:.4f}"
        )

    def close(self) -> None:
        pass
