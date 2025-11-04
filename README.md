# RL Trader – Sortino-Driven Reinforcement Learning Framework

This project reproduces and extends the ideas popularised by @notadamking for training reinforcement-learning trading agents. The framework focuses on modern deep RL tooling, a Sortino-ratio-centred objective, and an evaluation loop that searches for robust policies across varying market regimes.

## Highlights
- **Adaptive trading environment**: unified environment that handles long, short, flat, and close actions with position-aware state.
- **Multi-objective reward**: combines USD equity growth, BTC-denominated balance growth, and a ramped Sortino incentive with configurable weights and positive bonuses.
- **Rich feature set**: automatic engineering of volatility, momentum, RSI, MACD, ATR, Bollinger, multi-échelles de retours/volatilités réalisées, OBV et l’indicateur Heikin-Ashi Cauchy/ALMA issu du script TradingView (activable dans `prepare_dataframe`).
- **Agent population training**: launch multiple agents (feedforward or LSTM-based) with different seeds/hyperparameters, then select the most robust models on validation data.
- **Backtesting & reporting**: configurable pipeline to run fast validation backtests and detailed out-of-sample evaluations.

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project Layout
```
rl_trader/
  __init__.py
  config.py             # Global configuration & defaults
  data_provider.py      # Market data loading & feature engineering
  env.py                # Gymnasium-compatible trading environment
  rewards.py            # Sortino and auxiliary reward utilities
  callbacks.py          # Stable-Baselines3 callbacks (Sortino logging, eval)
  evaluation.py         # Post-training metrics, tear sheet helpers
  utils.py              # Shared helpers (seeding, logging, caching)
scripts/
  train_population.py   # Train a population of agents and select the best
  backtest.py           # Run backtests on saved policies
configs/
  population.yaml       # Hyperparameter sweeps for training runs
tests/
  test_rewards.py       # Unit tests for reward calculations
requirements.txt
pyproject.toml          # Optional project metadata (setuptools)
```

## Next Steps
1. Finalise environment, reward modules, and data pipelines. ✅
2. Implement population training script and evaluation tools. ✅
3. Iterate on hyperparameters and selection criteria to maximise Sortino.

## Preparing Market Data
The tooling expects OHLCV data in CSV format with at least these columns: `date`, `open`, `high`, `low`, `close`, `volume`.

1. Place your CSV under `data/` (un exemple déjà téléchargé via `yfinance`: `data/btc_usd_1h.csv`).
2. Vérifiez/ajustez `configs/population.yaml` (chemin du fichier, ratios train/validation/test, hyperparamètres).
3. Optionnel : étendre `rl_trader/data_provider.py` avec vos propres indicateurs ou sources de données alternatives.

## Reward Configuration
- `equity_weight`: importance du rendement de la balance en USD (croissance directe du capital).
- `btc_balance_weight`: poids accordé à la croissance de la balance exprimée en BTC (conversion automatique via le prix courant).
- `sortino_weight`: intensité du signal Sortino (différence + bonus positif contrôlé par `sortino_positive_bonus` au-dessus de `sortino_floor`).
- `warmup_steps`: adoucit l’activation du Sortino après `min_periods` pour éviter la paralysie au démarrage.
- `equity_clip`: limite les variations par pas pour stabiliser l’apprentissage et éviter les spikes.
- `drawdown_penalty`: applique une pénalité sur l’augmentation du drawdown (mesuré sur l’équity), utile pour forcer la réduction de risque en marché baissier.
- `position_reward`: petite prime lorsqu’une position est ouverte afin d’éviter que l’agent reste neutre trop longtemps.
- Blocs `risk`: définissent les garde-fous (drawdown stop, durée maximale en position, cooldown, cibles de volatilité et pénalité d’exposition).

Adaptez ces paramètres dans vos fichiers YAML afin d’aligner la récompense avec vos contraintes de gestion du risque.

## Training a Population
```bash
python scripts/train_population.py --config configs/population.yaml --output artifacts
```
- Agents defined in the YAML run sequentially.
- Le fichier de configuration inclut maintenant un agent `RecurrentPPO` (`MlpLstmPolicy`) pour tester une politique récurrente sur la même métrique Sortino.
- Validation Sortino is logged and the best checkpoint per agent is stored under `artifacts/<run>/models/<agent_name>/best_model.zip`.
- A population summary (`population_summary.json`) ranks agents by validation Sortino and records their out-of-sample metrics.

### Lancer un sweep automatique
```bash
python scripts/run_sweep.py --sweep configs/sweeps/long_sweep.yaml
```
- Le fichier de sweep définit la config de base et les overrides appliqués à chaque essai.
- Les runs sont enregistrés sous `artifacts/sweeps/<nom_sweep_timestamp>/` avec un `summary.json` récapitulatif.
- Utilisez `--workers` (>1) uniquement si vous avez plusieurs ressources disponibles (par défaut séquentiel).

## Backtesting a Model
```bash
python scripts/backtest.py \
  --model artifacts/<run>/models/ppo_sortino_base.zip \
  --data data/btc_usd_1h.csv \
  --config configs/env_backtest.yaml \
  --output reports/ppo_sortino_base_backtest.json
```
The script prints consolidated Sortino, Sharpe, CAGR, and drawdown metrics and optionally writes them to disk.

## Testing
Simple unit tests check the Sortino reward tracker:
```bash
pytest
```
If `pytest` is not available locally, install it via `pip install pytest` before executing the command.

## Ideas for Further Improvements
- Expand the reward signal with drawdown and volatility penalties tailored to different market regimes.
- Enrich features with alternative data (funding rates, order book imbalance, macro indicators).
- Integrate population-based training or Optuna sweeps to automate hyperparameter search.
- Add walk-forward validation utilities and Monte Carlo resampling for deeper robustness checks.

> **Note**: The repository does not ship historical data. Provide CSVs or enable networked data sources (e.g. `yfinance`) before running training scripts.
