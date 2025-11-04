#!/usr/bin/env python
"""Launch a sequence of training runs with parameter overrides."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep",
        required=True,
        help="Fichier YAML décrivant le sweep (config de base, overrides, options).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Nombre de processus à exécuter en parallèle (1 = séquentiel).",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_yaml(path: Path, data: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def apply_override(config: Dict[str, Any], key: str, value: Any) -> None:
    """Apply dotted overrides supporting list indices."""

    parts = key.split(".")
    target = config
    for idx, part in enumerate(parts[:-1]):
        if part.isdigit():
            part = int(part)
        if isinstance(part, int):
            target = target[part]
        else:
            target = target.setdefault(part, {})
    leaf = parts[-1]
    if leaf.isdigit():
        target[int(leaf)] = value
    else:
        target[leaf] = value


def apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    updated = copy.deepcopy(config)
    for key, value in overrides.items():
        apply_override(updated, key, value)
    return updated


def run_training(config_path: Path, output_dir: Path, env_extra: Dict[str, str]) -> subprocess.CompletedProcess:
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(env_extra)
    env.setdefault("PYTHONPATH", ".")
    env.setdefault("MPLCONFIGDIR", ".cache/matplotlib")
    command = [
        sys.executable,
        "scripts/train_population.py",
        "--config",
        str(config_path),
        "--output",
        str(output_dir),
    ]
    return subprocess.run(command, check=False, env=env)


def main() -> None:
    args = parse_args()
    sweep_path = Path(args.sweep)
    sweep_config = load_yaml(sweep_path)

    base_config_path = Path(sweep_config["base_config"])
    base_config = load_yaml(base_config_path)
    trials = sweep_config["trials"]

    run_root = Path(sweep_config.get("output_root", "artifacts/sweeps"))
    timestamp = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    sweep_root = run_root / f"{sweep_path.stem}_{timestamp}"
    sweep_root.mkdir(parents=True, exist_ok=True)

    summary = []

    for trial in trials:
        name = trial["name"]
        overrides = trial.get("overrides", {})
        trial_config = apply_overrides(base_config, overrides)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_yaml(tmp_path, trial_config)

        trial_output = sweep_root / name
        result = run_training(tmp_path, trial_output, env_extra={})
        status = "success" if result.returncode == 0 else f"failed({result.returncode})"

        summary.append(
            {
                "name": name,
                "status": status,
                "config": overrides,
                "output": str(trial_output),
            }
        )

        tmp_path.unlink(missing_ok=True)

    summary_path = sweep_root / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Sweep terminé. Résumé disponible dans {summary_path}")


if __name__ == "__main__":
    main()
