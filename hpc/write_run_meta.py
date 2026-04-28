#!/usr/bin/env python
"""Write a search_meta.json for a CI2026 run with all the fields needed for
the final comparison table. Reads val_scores.json from the experiment's
forecast directory and merges in hyperparameters supplied via env vars.

Required env vars: EXP_NAME, N_EPOCHS, BATCH_SIZE, LEARNING_RATE,
WEIGHT_DECAY, BEST_THRESHOLD, SEED, NOTES.

The cnn baseline architecture (hidden=128, n_blocks=4, input_dim=30) is
hard-coded here because long_main / long_alt both inherit the baseline
`cnn` config; if future runs use a different architecture, override the
network fields via env vars HIDDEN_DIM / N_LAYERS / INPUT_DIM."""
import json
import os
from pathlib import Path


def _env(name: str, default: str | None = None) -> str:
    val = os.environ.get(name, default)
    if val is None:
        raise SystemExit(f"[error] Missing required env var: {name}")
    return val


def _maybe_float(value: str) -> float | str:
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _maybe_int(value: str) -> int | str:
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def main() -> None:
    exp_name = _env("EXP_NAME")
    forecast_dir = Path("data/forecasts") / exp_name
    score_path = forecast_dir / "val_scores.json"
    meta_path = forecast_dir / "search_meta.json"
    log_csv_path = Path("data/models") / exp_name / "train_log.csv"

    if not score_path.exists():
        raise SystemExit(f"[error] val_scores.json not found at {score_path}")

    scores = json.loads(score_path.read_text())

    payload = {
        "exp_name": exp_name,
        "notes": _env("NOTES", ""),
        "model": {
            "_target_": "starter_kit.baselines.cnn.CNNModel",
            "n_epochs": _maybe_int(_env("N_EPOCHS")),
            "learning_rate": _maybe_float(_env("LEARNING_RATE")),
            "weight_decay": _maybe_float(_env("WEIGHT_DECAY")),
            "best_threshold": _maybe_float(_env("BEST_THRESHOLD")),
            "log_csv": True,
        },
        "network": {
            "_target_": "starter_kit.baselines.cnn.CNNNetwork",
            "input_dim": _maybe_int(_env("INPUT_DIM", "30")),
            "hidden_dim": _maybe_int(_env("HIDDEN_DIM", "128")),
            "n_layers": _maybe_int(_env("N_LAYERS", "4")),
        },
        "seed": _maybe_int(_env("SEED")),
        "batch_size": _maybe_int(_env("BATCH_SIZE")),
        "log_csv": str(log_csv_path),
        **scores,
    }

    meta_path.write_text(json.dumps(payload, indent=2))
    print("[result]", json.dumps(payload))


if __name__ == "__main__":
    main()
