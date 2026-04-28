#!/usr/bin/env python
"""Greedy ensemble selection over a candidate pool of trained runs.

Loads each candidate's 4 val_*.nc forecast arrays into memory once, then
greedily builds an ensemble by repeatedly trying to add the candidate
whose inclusion most improves the val score, stopping when no addition
helps. Reuses the scoring logic of `scripts/evaluate.py` (Validator,
to_ensemble_pred) so the score matches what the portal would produce.

Usage::

    python hpc/ensemble_search.py \\
        --candidates baseline_cnn_long_main_h100,baseline_cnn_long_seed0_h100,... \\
        --output_name baseline_cnn_ens_greedy \\
        [--start baseline_cnn_long_main_h100]

The `--candidates` list may be either a comma-separated list of run
names or a glob pattern matched against `data/forecasts/*`. When
omitted, the script considers every `data/forecasts/<run>` directory
that has all 4 val_*.nc files.

Element-wise averaging is used (forecasts already in [0,1]); after
mean we clip to [0,1]. AIMIP files keep their (1095, 64, 64) shape so
to_ensemble_pred can split them back into 3 members for CRPS.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate import Validator, to_ensemble_pred  # noqa: E402

FORECASTS_DIR = REPO_ROOT / "data" / "forecasts"
REFERENCE_DIR = REPO_ROOT / "data" / "train_data"
REGIONS = ["ERA5_1", "ERA5_2", "AIMIP_1", "AIMIP_2"]
REGION_FILES = {
    "ERA5_1": "val_era5_region1.nc",
    "ERA5_2": "val_era5_region2.nc",
    "AIMIP_1": "val_aimip_region1.nc",
    "AIMIP_2": "val_aimip_region2.nc",
}
TARGET_FILES = {
    "ERA5_1": "val_target_era5_region1.nc",
    "ERA5_2": "val_target_era5_region2.nc",
    "AIMIP_1": "val_target_aimip_region1.nc",
    "AIMIP_2": "val_target_aimip_region2.nc",
}


def _has_all_files(run_dir: Path) -> bool:
    return all((run_dir / f).exists() for f in REGION_FILES.values())


def _discover_candidates() -> List[str]:
    return [
        p.name
        for p in sorted(FORECASTS_DIR.iterdir())
        if p.is_dir() and _has_all_files(p) and not p.name.startswith("baseline_cnn_ens")
    ]


def _load_candidate(run: str) -> Dict[str, np.ndarray]:
    out = {}
    for region, fname in REGION_FILES.items():
        da = xr.open_dataarray(FORECASTS_DIR / run / fname).load()
        out[region] = da.values.astype(np.float32)
    return out


def _load_targets() -> Dict[str, xr.DataArray]:
    out = {}
    for region, fname in TARGET_FILES.items():
        out[region] = xr.open_dataarray(REFERENCE_DIR / fname).load()
    return out


def _coords_for_region(run: str, region: str) -> Dict[str, np.ndarray]:
    da = xr.open_dataarray(FORECASTS_DIR / run / REGION_FILES[region])
    return {dim: da[dim].values for dim in da.dims}


def _mean_to_dataarray(
    arr: np.ndarray, coords: Dict[str, np.ndarray], region: str
) -> xr.DataArray:
    return xr.DataArray(
        arr,
        dims=("sample", "lat", "lon"),
        coords={
            "sample": coords["sample"],
            "lat": coords["lat"],
            "lon": coords["lon"],
        },
        name="total_cloud_cover",
    )


def _score_mean(
    members: List[Dict[str, np.ndarray]],
    targets: Dict[str, xr.DataArray],
    coords_by_region: Dict[str, Dict[str, np.ndarray]],
    validator: Validator,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    means = {}
    for region in REGIONS:
        stacked = np.stack([m[region] for m in members], axis=0)
        m = stacked.mean(axis=0).clip(0.0, 1.0)
        means[region] = m
    pred_da = {
        region: _mean_to_dataarray(means[region], coords_by_region[region], region)
        for region in REGIONS
    }
    pred_da["AIMIP_1"] = to_ensemble_pred(pred_da["AIMIP_1"])
    pred_da["AIMIP_2"] = to_ensemble_pred(pred_da["AIMIP_2"])
    scores = validator(pred_da, targets)
    return scores, means


def _save_ensemble(
    means: Dict[str, np.ndarray],
    coords_by_region: Dict[str, Dict[str, np.ndarray]],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for region in REGIONS:
        da = _mean_to_dataarray(means[region], coords_by_region[region], region)
        da.to_netcdf(out_dir / REGION_FILES[region])


def greedy_select(
    candidates: List[str],
    start: Optional[List[str]] = None,
    max_size: Optional[int] = None,
) -> Tuple[List[str], List[dict]]:
    targets = _load_targets()
    pool: Dict[str, Dict[str, np.ndarray]] = {}
    coords_by_region: Dict[str, Dict[str, np.ndarray]] = {}

    print(f"[info] Loading {len(candidates)} candidates...", flush=True)
    for run in candidates:
        pool[run] = _load_candidate(run)
        if not coords_by_region:
            for region in REGIONS:
                coords_by_region[region] = _coords_for_region(run, region)

    validator = Validator()

    # Score each individual to seed the search.
    individual_scores: Dict[str, float] = {}
    for run in candidates:
        s, _ = _score_mean([pool[run]], targets, coords_by_region, validator)
        individual_scores[run] = s["score"]
    ordered = sorted(individual_scores.items(), key=lambda kv: kv[1], reverse=True)
    print("[info] Individual scores (top to bottom):")
    for name, s in ordered:
        print(f"  {s:.6f}  {name}")

    if start:
        chosen = list(start)
    else:
        chosen = [ordered[0][0]]

    members = [pool[r] for r in chosen]
    cur_scores, _ = _score_mean(members, targets, coords_by_region, validator)
    cur_score = cur_scores["score"]
    history = [{"step": 0, "added": chosen, "score": cur_score, **cur_scores}]
    print(
        f"[step 0] start={chosen} score={cur_score:.6f}",
        flush=True,
    )

    remaining = [r for r in candidates if r not in chosen]
    step = 0
    while remaining and (max_size is None or len(chosen) < max_size):
        step += 1
        best_addition: Optional[str] = None
        best_score = cur_score
        best_full: Optional[Dict[str, float]] = None
        for r in remaining:
            trial_members = members + [pool[r]]
            s, _ = _score_mean(trial_members, targets, coords_by_region, validator)
            if s["score"] > best_score:
                best_score = s["score"]
                best_addition = r
                best_full = s
        if best_addition is None:
            print(
                f"[step {step}] no addition improves score above {cur_score:.6f}; stop.",
                flush=True,
            )
            break
        chosen.append(best_addition)
        members.append(pool[best_addition])
        cur_score = best_score
        history.append(
            {
                "step": step,
                "added": [best_addition],
                "score": cur_score,
                **(best_full or {}),
            }
        )
        print(
            f"[step {step}] +{best_addition} -> score={cur_score:.6f} (size={len(chosen)})",
            flush=True,
        )
        remaining = [r for r in candidates if r not in chosen]
    return chosen, history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", default="", help="comma-separated runs (default: auto-discover)")
    ap.add_argument("--start", default="", help="comma-separated starting runs (default: best individual)")
    ap.add_argument("--max_size", type=int, default=None)
    ap.add_argument("--output_name", default="baseline_cnn_ens_greedy", help="dir name for the saved ensemble")
    ap.add_argument("--save", action="store_true", help="save ensemble .nc files for the final selection")
    ap.add_argument("--team_name", default="my_team")
    args = ap.parse_args()

    if args.candidates:
        candidates = [c.strip() for c in args.candidates.split(",") if c.strip()]
    else:
        candidates = _discover_candidates()
    candidates = [c for c in candidates if (FORECASTS_DIR / c).is_dir() and _has_all_files(FORECASTS_DIR / c)]
    if len(candidates) < 2:
        raise SystemExit("[error] need at least 2 candidates with all forecast files")

    start = [s.strip() for s in args.start.split(",") if s.strip()] or None

    chosen, history = greedy_select(candidates, start=start, max_size=args.max_size)
    print()
    print(f"[result] best ensemble (n={len(chosen)} members):")
    for r in chosen:
        print(f"  - {r}")

    final = history[-1]
    print(
        f"[result] final score={final['score']:.6f}  "
        f"mae_era5_r1={final.get('mae_era5_region1', 0):.6f}  "
        f"mae_era5_r2={final.get('mae_era5_region2', 0):.6f}  "
        f"crps_aimip_r1={final.get('crps_aimip_region1', 0):.6f}  "
        f"crps_aimip_r2={final.get('crps_aimip_region2', 0):.6f}"
    )

    if args.save:
        targets = _load_targets()
        coords_by_region = {
            region: _coords_for_region(chosen[0], region) for region in REGIONS
        }
        validator = Validator()
        members = [_load_candidate(r) for r in chosen]
        scores, means = _score_mean(members, targets, coords_by_region, validator)
        out_dir = FORECASTS_DIR / args.output_name
        _save_ensemble(means, coords_by_region, out_dir)
        scores_payload = dict(scores)
        scores_payload["team_name"] = args.team_name
        (out_dir / "val_scores.json").write_text(json.dumps(scores_payload))
        meta = {
            "exp_name": args.output_name,
            "notes": (
                f"greedy-selected ensemble over {len(candidates)} "
                f"candidates; n_members={len(chosen)}"
            ),
            "model": {
                "_target_": "ensemble.MeanForecastEnsemble",
                "n_members": len(chosen),
            },
            "network": {
                "_target_": "starter_kit.baselines.cnn.CNNNetwork",
            },
            "members": chosen,
            **scores_payload,
        }
        (out_dir / "search_meta.json").write_text(json.dumps(meta, indent=2))
        history_path = out_dir / "selection_history.json"
        history_path.write_text(json.dumps(history, indent=2))
        print(f"[info] Saved ensemble to {out_dir}")


if __name__ == "__main__":
    main()
