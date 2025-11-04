#!/usr/bin/env python
"""Backtest a trained RL trading policy on supplied market data."""

from __future__ import annotations

import argparse
import json
import pathlib

import yaml
from stable_baselines3 import PPO

from rl_trader.config import RewardConfig, TradingConfig
from rl_trader.data_provider import load_ohlcv_csv, prepare_dataframe
from rl_trader.env import TradingEnv
from rl_trader.evaluation import evaluate_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to trained SB3 model (.zip).")
    parser.add_argument("--data", required=True, help="CSV file containing market data.")
    parser.add_argument(
        "--config",
        help="Optional YAML file overriding environment configuration.",
    )
    parser.add_argument("--output", help="Optional path to write JSON report.")
    parser.add_argument("--episodes", type=int, default=1, help="Number of evaluation episodes.")
    return parser.parse_args()


def load_config(path: str | None) -> TradingConfig:
    if path is None:
        return TradingConfig()

    with pathlib.Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    reward_cfg = payload.get("reward", {})
    reward = RewardConfig(**reward_cfg)
    payload.pop("reward", None)
    return TradingConfig(reward=reward, **payload)


def main() -> None:
    args = parse_args()
    model = PPO.load(args.model)

    cfg = load_config(args.config)
    df = load_ohlcv_csv(args.data)
    prepared = prepare_dataframe(df, price_column=cfg.price_column)
    env = TradingEnv(data=prepared, config=cfg)

    results = evaluate_model(model, env, episodes=args.episodes)
    metrics = {
        "episodes": len(results),
        "sortino_mean": float(sum(r.sortino for r in results) / len(results)),
        "cumulative_return_mean": float(sum(r.cumulative_return for r in results) / len(results)),
        "max_drawdown_mean": float(sum(r.max_drawdown for r in results) / len(results)),
        "sharpe_mean": float(sum(r.sharpe for r in results) / len(results)),
    }

    print(json.dumps(metrics, indent=2))

    if args.output:
        with pathlib.Path(args.output).open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)


if __name__ == "__main__":
    main()
