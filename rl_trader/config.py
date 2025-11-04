"""Central configuration objects used across the RL trader package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class RewardConfig:
    """Configuration for Sortino-based reward shaping."""

    target_return: float = 0.0  # target threshold (risk-free) per step
    min_periods: int = 30  # lookback before activating Sortino reward
    window: Optional[int] = 252  # rolling window length, None for expanding
    downside_penalty: float = 0.0  # penalty multiplier on negative returns
    trade_penalty: float = 0.0  # penalty per trade to discourage churn
    flat_penalty: float = 0.0  # penalty for staying flat too long
    clip_reward: Optional[float] = 10.0  # clip absolute reward if set
    equity_weight: float = 1.0  # weight for USD-denominated equity growth
    btc_balance_weight: float = 0.5  # weight for BTC-denominated balance growth
    sortino_weight: float = 1.5  # weight applied to sortino-driven component
    sortino_positive_bonus: float = 0.05  # bonus scaling for positive sortino
    sortino_floor: float = 0.0  # floor before positive bonus kicks in
    warmup_steps: int = 100  # additional steps after min_periods for ramp-up
    equity_clip: Optional[float] = 0.05  # clip for equity/btc returns per step
    drawdown_penalty: float = 0.0  # penalty multiplier on incremental drawdown
    position_reward: float = 0.0  # bonus when holding a non-flat position
    volatility_target: Optional[float] = None  # target realised volatility for adaptive adjustments
    volatility_scale: float = 1.0  # scale controlling volatility penalty strength
    volatility_position_scaler: float = 0.0  # reduce position reward when volatility exceeds target


@dataclass
class TradingConfig:
    """Top-level configuration for the trading environment."""

    initial_equity: float = 100_000.0
    max_position_size: float = 1.0  # leverage relative to equity
    commission: float = 0.0005  # proportional transaction cost
    slippage: float = 0.0002  # proportional slippage per trade
    time_fee: float = 0.0  # cost per step (e.g., financing)
    hold_penalty_after_steps: Optional[int] = None
    reward: RewardConfig = field(default_factory=RewardConfig)
    feature_columns: Optional[List[str]] = None
    price_column: str = "close"
    return_column: str = "return"
    allow_partial_closes: bool = False
    maximum_position_duration: Optional[int] = None  # steps before force flat
    random_start: bool = False  # randomise starting index for each episode
    risk: Optional["RiskConfig"] = None


DEFAULT_CONFIG: Dict[str, TradingConfig] = {
    "base": TradingConfig(),
}


@dataclass
class RiskConfig:
    """Additional risk controls applied during training."""

    max_drawdown_close: Optional[float] = None  # fraction (0-1) drawdown stop
    max_position_steps: Optional[int] = None  # force close after N steps
    cooldown_steps: int = 0  # enforced flat period after risk event
    volatility_window: int = 48  # window for realised volatility check
    volatility_target: Optional[float] = None  # trigger to penalise exposure
    exposure_penalty: float = 0.0  # penalty per unit volatility above target
