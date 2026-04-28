#!/usr/bin/env python
"""Summarize all CI2026 forecast runs into a single comparison table.

For each `data/forecasts/<exp>/val_scores.json`, also load the optional
`search_meta.json` to recover hyperparameters. For runs that lack a
search_meta (e.g. baseline_cnn_v1, the v2/v3 H100 runs), fall back to
inferring hyperparameters from the experiment's hydra `config.yaml` plus
the model registry below.

Outputs:
  - markdown table to stdout
  - csv at data/forecasts/all_runs_summary.csv

The columns match the schema requested for the final comparison:
notes, model._target_, n_epochs, learning_rate, weight_decay,
best_threshold, log_csv, network._target_, input_dim, hidden_dim,
n_layers, seed, batch_size, mae_era5_region1, mae_era5_region2,
crps_aimip_region1, crps_aimip_region2, score.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml
from omegaconf import OmegaConf

TRAIN_DEFAULTS = {"n_epochs": 10, "batch_size": 32, "learning_rate": 0.001, "seed": 42}


REPO_ROOT = Path(__file__).resolve().parents[1]
FORECASTS_DIR = REPO_ROOT / "data" / "forecasts"
MODELS_DIR = REPO_ROOT / "data" / "models"
CONFIGS_DIR = REPO_ROOT / "configs"

COLUMNS = [
    "exp_name",
    "notes",
    "model._target_",
    "n_epochs",
    "learning_rate",
    "weight_decay",
    "best_threshold",
    "log_csv",
    "network._target_",
    "input_dim",
    "hidden_dim",
    "n_layers",
    "seed",
    "batch_size",
    "mae_era5_region1",
    "mae_era5_region2",
    "crps_aimip_region1",
    "crps_aimip_region2",
    "score",
]


def _read_yaml(path: Path) -> Dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _try_load_hydra_config(exp_name: str) -> Dict[str, Any]:
    """Recover the resolved Hydra config from `data/models/<exp>/hydra/config.yaml`.

    Note: hydra writes config.yaml on each run, so for runs that ran
    train + forecast in the same dir, this file holds the FORECAST config
    (with input_path, output_path) but typically still contains the model
    sub-tree. We resolve OmegaConf interpolations using train.yaml defaults
    as a fallback for unresolved values like `${n_epochs}`.
    """
    candidate = MODELS_DIR / exp_name / "hydra" / "config.yaml"
    if not candidate.exists():
        return {}
    try:
        raw = OmegaConf.load(str(candidate))
    except Exception:
        return {}
    merged = OmegaConf.create({**TRAIN_DEFAULTS, **OmegaConf.to_container(raw, resolve=False)})
    try:
        return OmegaConf.to_container(merged, resolve=True)
    except Exception:
        return OmegaConf.to_container(merged, resolve=False) or {}


def _model_target_to_arch_defaults(target: str) -> Dict[str, Any]:
    """Hard-coded architecture defaults for known model families."""
    if target.endswith("CNNModel") or target.endswith("CNNNetwork"):
        return {"input_dim": 30, "hidden_dim": 128, "n_layers": 4}
    if target.endswith("MLPModel") or target.endswith("MLPNetwork"):
        return {"input_dim": 30, "hidden_dim": None, "n_layers": None}
    return {}


def _row_from_meta(meta: Dict[str, Any], scores: Dict[str, Any]) -> Dict[str, Any]:
    model = meta.get("model", {})
    network = meta.get("network", {})
    return {
        "exp_name": meta.get("exp_name"),
        "notes": meta.get("notes", ""),
        "model._target_": model.get("_target_"),
        "n_epochs": model.get("n_epochs"),
        "learning_rate": model.get("learning_rate", meta.get("learning_rate")),
        "weight_decay": model.get("weight_decay", meta.get("weight_decay")),
        "best_threshold": model.get("best_threshold"),
        "log_csv": meta.get("log_csv"),
        "network._target_": network.get("_target_"),
        "input_dim": network.get("input_dim"),
        "hidden_dim": network.get("hidden_dim"),
        "n_layers": network.get(
            "n_layers", network.get("n_blocks")
        ),
        "seed": meta.get("seed"),
        "batch_size": meta.get("batch_size"),
        "mae_era5_region1": scores.get("mae_era5_region1"),
        "mae_era5_region2": scores.get("mae_era5_region2"),
        "crps_aimip_region1": scores.get("crps_aimip_region1"),
        "crps_aimip_region2": scores.get("crps_aimip_region2"),
        "score": scores.get("score"),
    }


def _row_from_hydra(
    exp_name: str, scores: Dict[str, Any], notes: str = ""
) -> Dict[str, Any]:
    cfg = _try_load_hydra_config(exp_name)
    model = cfg.get("model", {}) or {}
    network = cfg.get("network", {}) or {}
    target = model.get("_target_", "")
    arch = _model_target_to_arch_defaults(target)
    log_csv = MODELS_DIR / exp_name / "train_log.csv"
    return {
        "exp_name": exp_name,
        "notes": notes,
        "model._target_": target or None,
        "n_epochs": cfg.get("n_epochs", model.get("n_epochs")),
        "learning_rate": cfg.get(
            "learning_rate", model.get("learning_rate")
        ),
        "weight_decay": model.get("weight_decay"),
        "best_threshold": model.get("best_threshold"),
        "log_csv": str(log_csv) if log_csv.exists() else None,
        "network._target_": network.get("_target_"),
        "input_dim": network.get("input_dim", arch.get("input_dim")),
        "hidden_dim": network.get("hidden_dim", arch.get("hidden_dim")),
        "n_layers": network.get(
            "n_layers", network.get("n_blocks", arch.get("n_layers"))
        ),
        "seed": cfg.get("seed"),
        "batch_size": cfg.get("batch_size"),
        "mae_era5_region1": scores.get("mae_era5_region1"),
        "mae_era5_region2": scores.get("mae_era5_region2"),
        "crps_aimip_region1": scores.get("crps_aimip_region1"),
        "crps_aimip_region2": scores.get("crps_aimip_region2"),
        "score": scores.get("score"),
    }


def _iter_experiments() -> Iterable[Path]:
    for child in sorted(FORECASTS_DIR.iterdir()):
        if child.is_dir() and (child / "val_scores.json").exists():
            yield child


def _format_md(rows: list[Dict[str, Any]]) -> str:
    header = "| " + " | ".join(COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    lines = [header, sep]
    for row in rows:
        cells = []
        for col in COLUMNS:
            val = row.get(col)
            if isinstance(val, float):
                cells.append(f"{val:.6f}")
            elif val is None:
                cells.append("-")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    rows: list[Dict[str, Any]] = []
    for exp_dir in _iter_experiments():
        exp_name = exp_dir.name
        scores = json.loads((exp_dir / "val_scores.json").read_text())
        meta_path = exp_dir / "search_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if "model" in meta and isinstance(meta["model"], dict):
                row = _row_from_meta(meta, scores)
            else:
                row = _row_from_hydra(
                    exp_name, scores, notes=meta.get("notes", "")
                )
                row.update(
                    {
                        "n_epochs": meta.get("n_epochs", row["n_epochs"]),
                        "learning_rate": meta.get(
                            "learning_rate", row["learning_rate"]
                        ),
                        "weight_decay": meta.get(
                            "weight_decay", row["weight_decay"]
                        ),
                        "seed": meta.get("seed", row["seed"]),
                        "batch_size": meta.get(
                            "batch_size", row["batch_size"]
                        ),
                    }
                )
        else:
            row = _row_from_hydra(exp_name, scores)
        rows.append(row)

    rows.sort(key=lambda r: (r.get("score") or 0.0), reverse=True)

    md = _format_md(rows)
    print(md)

    out_csv = FORECASTS_DIR / "all_runs_summary.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c) for c in COLUMNS})
    print(f"\n[summary] Wrote CSV: {out_csv}")


if __name__ == "__main__":
    main()
