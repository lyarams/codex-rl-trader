"""Stable-Baselines3 callbacks tailored for Sortino-centric evaluation."""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .evaluation import evaluate_model
from .utils import ensure_dir


class SortinoEvalCallback(BaseCallback):
    """Evaluate agent using Sortino ratio and persist the best checkpoint."""

    def __init__(
        self,
        eval_env,
        eval_freq: int = 10_000,
        n_eval_episodes: int = 1,
        deterministic: bool = True,
        best_model_save_path: str | None = None,
    ) -> None:
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.deterministic = deterministic
        self.best_model_save_path = best_model_save_path
        self.best_sortino = -np.inf

    def _init_callback(self) -> None:
        if self.best_model_save_path:
            ensure_dir(self.best_model_save_path)

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True

        results = evaluate_model(
            self.model,
            self.eval_env,
            episodes=self.n_eval_episodes,
            deterministic=self.deterministic,
        )
        sortinos = np.array([res.sortino for res in results], dtype=np.float32)
        mean_sortino = float(np.mean(sortinos))
        self.logger.record("eval/sortino_mean", mean_sortino)
        self.logger.record("eval/sortino_std", float(np.std(sortinos)))

        if mean_sortino > self.best_sortino:
            self.best_sortino = mean_sortino
            self.logger.record("eval/best_sortino", self.best_sortino)
            if self.best_model_save_path:
                path = ensure_dir(self.best_model_save_path)
                self.model.save(path / "best_model")
        return True
