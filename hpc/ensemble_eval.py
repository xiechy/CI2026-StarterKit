#!/usr/bin/env python
"""Element-wise average of forecast files across multiple runs and evaluate.

For each of the 4 val files (ERA5_1, ERA5_2, AIMIP_1, AIMIP_2) the script
loads the corresponding `data/forecasts/<run>/val_*.nc` from every run in
`--runs`, averages them along a new "model" dim, clips to [0,1], and saves
the result under `data/forecasts/<output_name>/`. It then invokes
`scripts/evaluate.py` to produce `val_scores.json`, and writes a
`search_meta.json` that documents the ensemble.

Note on AIMIP: the portal evaluator (and `scripts/evaluate.py`) re-uses
`scripts.evaluate.to_ensemble_pred`, which splits the AIMIP `sample` dim
into the original 3 members. Element-wise averaging across seeds keeps
the (1095, 64, 64) shape, so the same 3-member structure is preserved
and CRPS is still well-defined. Submission-format-compatible.

Usage::

    python hpc/ensemble_eval.py \\
        --runs baseline_cnn_long_main_h100,baseline_cnn_long_seed0_h100,... \\
        --output_name baseline_cnn_long_ens4_h100 \\
        --notes "4-seed ensemble of long_main config"
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List

import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
FORECASTS_DIR = REPO_ROOT / "data" / "forecasts"
REFERENCE_DIR = REPO_ROOT / "data" / "train_data"


def _regions_for(prefix: str) -> List[str]:
    return [
        f"{prefix}_era5_region1",
        f"{prefix}_era5_region2",
        f"{prefix}_aimip_region1",
        f"{prefix}_aimip_region2",
    ]


def _check_runs(runs: List[str], regions: List[str]) -> None:
    missing = []
    for run in runs:
        for region in regions:
            p = FORECASTS_DIR / run / f"{region}.nc"
            if not p.exists():
                missing.append(str(p))
    if missing:
        raise SystemExit(
            "[error] Missing forecast files:\n  "
            + "\n  ".join(missing)
        )


def _ensemble_one(region: str, runs: List[str], out_path: Path) -> None:
    arrays = []
    for run in runs:
        p = FORECASTS_DIR / run / f"{region}.nc"
        da = xr.open_dataarray(p)
        arrays.append(da)
    stacked = xr.concat(arrays, dim="model")
    averaged = stacked.mean(dim="model").clip(0.0, 1.0)
    averaged.name = arrays[0].name or "total_cloud_cover"
    averaged.attrs.update(arrays[0].attrs)
    averaged.to_netcdf(out_path)


def _run_evaluate(out_dir: Path, team_name: str, prefix: str = "val") -> dict:
    score_path = out_dir / f"{prefix}_scores.json"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate.py"),
        "--prediction_dir",
        str(out_dir),
        "--reference_dir",
        str(REFERENCE_DIR),
        "--prefix",
        prefix,
        "--to_json",
        "--team_name",
        team_name,
        "--output_path",
        str(score_path),
    ]
    print("[info] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    return json.loads(score_path.read_text())


def _write_meta(
    out_dir: Path,
    output_name: str,
    runs: List[str],
    notes: str,
    scores: dict,
) -> None:
    member_metas = []
    for run in runs:
        meta_path = FORECASTS_DIR / run / "search_meta.json"
        if meta_path.exists():
            try:
                member_metas.append(json.loads(meta_path.read_text()))
            except Exception:
                member_metas.append({"exp_name": run})
        else:
            member_metas.append({"exp_name": run})

    seeds = sorted({m.get("seed") for m in member_metas if m.get("seed") is not None})
    payload = {
        "exp_name": output_name,
        "notes": notes
        or f"ensemble of {len(runs)} runs (mean of forecasts) -- members: {', '.join(runs)}",
        "model": {
            "_target_": "ensemble.MeanForecastEnsemble",
            "n_members": len(runs),
            "ensemble_seeds": seeds,
        },
        "network": {
            "_target_": "starter_kit.baselines.cnn.CNNNetwork",
            "input_dim": 30,
            "hidden_dim": 128,
            "n_layers": 4,
        },
        "members": runs,
        "log_csv": None,
        **scores,
    }
    (out_dir / "search_meta.json").write_text(json.dumps(payload, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs", required=True, help="comma-separated run names"
    )
    ap.add_argument(
        "--output_name", required=True, help="ensemble run/output dir name"
    )
    ap.add_argument(
        "--prefix",
        default="val",
        choices=["val", "test"],
        help="which forecast suite to average (val: has targets so we evaluate; test: no targets, skip evaluate)",
    )
    ap.add_argument(
        "--team_name", default="my_team"
    )
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    if len(runs) < 2:
        raise SystemExit("[error] need at least 2 runs to ensemble")

    regions = _regions_for(args.prefix)
    _check_runs(runs, regions)

    out_dir = FORECASTS_DIR / args.output_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for region in regions:
        _ensemble_one(region, runs, out_dir / f"{region}.nc")
        print(f"[info] Wrote averaged forecast: {out_dir / f'{region}.nc'}")

    if args.prefix == "val":
        scores = _run_evaluate(out_dir, args.team_name, prefix=args.prefix)
        print(f"[info] Ensemble {args.prefix}_scores:", json.dumps(scores))
        _write_meta(out_dir, args.output_name, runs, args.notes, scores)
        print(f"[info] Wrote search_meta.json under {out_dir}")
    else:
        # No targets exist for the test split locally; skip evaluate.
        print(f"[info] prefix=test: skipping evaluate (no test targets locally).")
        meta_path = out_dir / "search_meta.json"
        existing = {}
        if meta_path.exists():
            try:
                existing = json.loads(meta_path.read_text())
            except Exception:
                existing = {}
        existing["test_members"] = runs
        existing["test_notes"] = args.notes
        meta_path.write_text(json.dumps(existing, indent=2))
        print(f"[info] Updated search_meta.json under {out_dir}")


if __name__ == "__main__":
    main()
