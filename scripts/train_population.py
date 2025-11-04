#!/usr/bin/env python
"""Train a population of RL trading agents and select the best performers."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
from typing import Any, Dict, List

import yaml
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_trader.callbacks import SortinoEvalCallback
from rl_trader.config import RewardConfig, TradingConfig, RiskConfig
from rl_trader.data_provider import load_ohlcv_csv, prepare_dataframe, time_split
from rl_trader.env import TradingEnv
from rl_trader.evaluation import evaluate_model
from rl_trader.utils import ensure_dir, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to population YAML config.")
    parser.add_argument("--output", default="artifacts", help="Directory to store results.")
    parser.add_argument("--run-name", default=None, help="Optional run name override.")
    return parser.parse_args()


def build_trading_config(raw: Dict[str, Any]) -> TradingConfig:
    reward_kwargs = raw.pop("reward", {})
    reward = RewardConfig(**reward_kwargs)
    risk_kwargs = raw.pop("risk", None)
    risk = RiskConfig(**risk_kwargs) if risk_kwargs else None
    return TradingConfig(reward=reward, risk=risk, **raw)


def make_env(data, config: TradingConfig, seed: int | None = None):
    def _init():
        return TradingEnv(data=data.copy(), config=config, seed=seed)

    return _init


ALGORITHMS = {
    "PPO": PPO,
    "RecurrentPPO": RecurrentPPO,
}


def main() -> None:
    args = parse_args()
    config_path = pathlib.Path(args.config)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)

    dataset_cfg = payload["dataset"]
    population_cfg = payload["population"]
    trading_cfg = build_trading_config(payload.get("environment", {}))
    seed = payload.get("seed")

    set_global_seed(seed)

    raw_df = load_ohlcv_csv(dataset_cfg["path"], parse_dates=dataset_cfg.get("parse_dates", True))
    prepared = prepare_dataframe(raw_df, price_column=dataset_cfg.get("price_column", "close"))
    splits = time_split(
        prepared,
        train_ratio=dataset_cfg.get("train_ratio", 0.7),
        validation_ratio=dataset_cfg.get("validation_ratio", 0.15),
    )

    run_name = args.run_name or dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_dir = ensure_dir(pathlib.Path(args.output) / run_name)
    models_dir = ensure_dir(output_dir / "models")
    reports_dir = ensure_dir(output_dir / "reports")

    summary: List[Dict[str, Any]] = []

    for raw_agent_cfg in population_cfg:
        agent_cfg = dict(raw_agent_cfg)
        agent_name = agent_cfg.pop("name", f"agent_{len(summary)}")
        agent_seed = agent_cfg.pop("seed", seed)
        eval_freq = agent_cfg.pop("eval_freq", 10_000)
        eval_rollouts = agent_cfg.pop("eval_rollouts", 1)
        n_eval_episodes = agent_cfg.pop("n_eval_episodes", 1)
        deterministic_eval = agent_cfg.pop("deterministic_eval", True)

        env_fn = make_env(splits.train, trading_cfg, seed=agent_seed)
        train_env = DummyVecEnv([env_fn])

        eval_env = TradingEnv(data=splits.validation.copy(), config=trading_cfg, seed=agent_seed)
        callback = SortinoEvalCallback(
            eval_env=eval_env,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=deterministic_eval,
            best_model_save_path=str(models_dir / agent_name),
        )

        algo_name = agent_cfg.pop("algo", "PPO")
        if algo_name not in ALGORITHMS:
            raise ValueError(f"Algorithme '{algo_name}' non supporté. Choisir parmi {list(ALGORITHMS)}.")
        AlgorithmCls = ALGORITHMS[algo_name]

        policy = agent_cfg.pop("policy", "MlpPolicy")
        total_timesteps = agent_cfg.pop("timesteps")

        model = AlgorithmCls(
            policy=policy,
            env=train_env,
            seed=agent_seed,
            tensorboard_log=str(output_dir / "tensorboard"),
            **{k: v for k, v in agent_cfg.items() if k not in {"name"}},
        )

        model.learn(total_timesteps=total_timesteps, callback=callback)

        val_results = evaluate_model(model, eval_env, episodes=eval_rollouts)
        val_sortinos = [res.sortino for res in val_results]
        val_cagr = [res.cumulative_return for res in val_results]

        test_env = TradingEnv(data=splits.test.copy(), config=trading_cfg, seed=agent_seed)
        test_results = evaluate_model(model, test_env, episodes=eval_rollouts)
        test_sortinos = [res.sortino for res in test_results]
        test_cagr = [res.cumulative_return for res in test_results]

        model_path = models_dir / f"{agent_name}.zip"
        model.save(model_path)

        summary.append(
            {
                "agent": agent_name,
                "seed": agent_seed,
                "timesteps": total_timesteps,
                "validation_sortino_mean": float(sum(val_sortinos) / len(val_sortinos)),
                "validation_sortino_max": float(max(val_sortinos)),
                "validation_cumulative_return": float(sum(val_cagr) / len(val_cagr)),
                "test_sortino_mean": float(sum(test_sortinos) / len(test_sortinos)),
                "test_cumulative_return": float(sum(test_cagr) / len(test_cagr)),
                "model_path": str(model_path),
            }
        )

        with (reports_dir / f"{agent_name}_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(summary[-1], handle, indent=2)

    summary.sort(key=lambda item: item["validation_sortino_mean"], reverse=True)

    with (output_dir / "population_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    best_agent = summary[0]
    print("Best agent:", best_agent["agent"])
    print("Validation Sortino:", best_agent["validation_sortino_mean"])
    print("Model path:", best_agent["model_path"])


if __name__ == "__main__":
    main()
