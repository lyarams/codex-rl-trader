import numpy as np

from rl_trader.config import RewardConfig
from rl_trader.rewards import SortinoRewardTracker, sortino_ratio


def test_sortino_ratio_handles_empty():
    assert sortino_ratio([]) == 0.0


def test_sortino_ratio_positive_series():
    data = np.full(100, 0.01)
    ratio = sortino_ratio(data)
    assert ratio > 0


def test_sortino_tracker_reward_increases_with_sortino_gain():
    config = RewardConfig(min_periods=5, clip_reward=None, sortino_weight=1.0)
    tracker = SortinoRewardTracker(config=config)
    for _ in range(10):
        tracker.step(realised_return=0.02, equity_return=0.01, drawdown=0.0, position_active=True)
    assert tracker.last_sortino > 0
    assert tracker.returns.mean() > 0


def test_reward_positive_with_equity_growth():
    config = RewardConfig(
        min_periods=5,
        clip_reward=None,
        sortino_weight=0.0,
        equity_weight=1.0,
        btc_balance_weight=0.0,
        equity_clip=None,
    )
    tracker = SortinoRewardTracker(config=config)
    reward_up = tracker.step(realised_return=0.0, equity_return=0.02, drawdown=0.0, position_active=True)
    reward_down = tracker.step(realised_return=0.0, equity_return=-0.02, drawdown=0.1, position_active=False)
    assert reward_up > 0
    assert reward_down < reward_up
