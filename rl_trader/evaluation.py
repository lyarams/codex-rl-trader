"""Evaluation helpers for trained policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from .rewards import sortino_ratio


@dataclass
class EpisodeResult:
    returns: np.ndarray
    equity_curve: np.ndarray
    actions: np.ndarray

    @property
    def cumulative_return(self) -> float:
        return float(np.prod(1.0 + self.returns) - 1.0)

    @property
    def sortino(self) -> float:
        return float(sortino_ratio(self.returns))

    @property
    def sharpe(self) -> float:
        std = self.returns.std()
        if std == 0:
            return 0.0
        return float(self.returns.mean() / std)

    @property
    def max_drawdown(self) -> float:
        peak = -np.inf
        max_dd = 0.0
        for equity in self.equity_curve:
            if equity > peak:
                peak = equity
            drawdown = 1.0 - equity / peak if peak != 0 else 0.0
            max_dd = max(max_dd, drawdown)
        return float(max_dd)


def run_episode(
    model: BaseAlgorithm,
    env,
    deterministic: bool = True,
) -> EpisodeResult:
    obs, _ = env.reset()
    done = False
    returns: List[float] = []
    equity: List[float] = []
    actions: List[int] = []
    state = None
    episode_start = np.array([True], dtype=bool)

    while not done:
        action, state = model.predict(
            obs,
            state=state,
            episode_start=episode_start,
            deterministic=deterministic,
        )
        if isinstance(action, np.ndarray):
            action_scalar = int(action.flat[0])
        else:
            action_scalar = int(action)

        obs, _, terminated, truncated, info = env.step(action_scalar)
        done = terminated or truncated
        returns.append(info.get("return", 0.0))
        equity.append(info.get("equity", 0.0))
        actions.append(action_scalar)
        episode_start = np.array([done], dtype=bool)

    return EpisodeResult(
        returns=np.asarray(returns, dtype=np.float32),
        equity_curve=np.asarray(equity, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int32),
    )


def evaluate_model(
    model: BaseAlgorithm,
    env,
    episodes: int = 1,
    deterministic: bool = True,
) -> Tuple[EpisodeResult, ...]:
    results = []
    for _ in range(episodes):
        results.append(run_episode(model, env, deterministic=deterministic))
    return tuple(results)
