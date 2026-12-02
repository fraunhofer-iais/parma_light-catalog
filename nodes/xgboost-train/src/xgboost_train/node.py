"""Train a gradient-boosted tree classifier (XGBoost) on a tabular training table.

Release gate (scenario 3): the retraining step of a pipeline whose model only ships
after the assessment nodes downstream have passed. The model is written in
XGBoost's own JSON format (portable across versions and languages, no pickle).

Columns: every column except TARGET and ID_COLUMN is a feature (numeric).
A seeded 80/20 split gives the validation figures in the training summary.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

NODE, VERSION = "xgboost-train", "0.1.0"
DEFAULT_PARAMS = {"objective": "binary:logistic", "max_depth": 4, "eta": 0.1, "subsample": 0.8,
                  "colsample_bytree": 0.8, "eval_metric": "logloss"}


def env_path(var: str, default: str) -> Path:
    """Where a channel is: the env var if set (local runs), else the fixed container path (PARMA mounts it there)."""
    return Path(os.environ.get(var, default))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            h.update(f.relative_to(path).as_posix().encode() + b"\0" + bytes.fromhex(sha256(f)))
        return h.hexdigest()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(name: str, passed, value=None, limit=None) -> dict:
    return {"name": name, "passed": bool(passed), "value": value, "limit": limit}


def write_report(path: Path, inputs: dict, results: dict, checks: list) -> None:
    """The envelope every report of this repository has (parma-catalog/report/v1): what went in
    (sha256), what came out, the checks against the configured limits, and whether all passed."""
    report = {"schema": "parma-catalog/report/v1", "node": NODE, "version": VERSION,
              "inputs": {k: "sha256:" + sha256(p) for k, p in inputs.items()},
              "results": results, "checks": checks, "passed": all(c["passed"] for c in checks)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True, default=_plain) + "\n")


def _plain(value):
    """numpy scalars and arrays in reports."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def main() -> None:
    train_path = env_path("TRAIN", "/data/in/train.parquet")
    model_path = env_path("MODEL", "/data/out/model.json")
    summary_path = env_path("SUMMARY", "/data/out/training_summary.json")
    target = os.environ.get("TARGET", "label")
    id_col = os.environ.get("ID_COLUMN", "id")
    rounds = int(os.environ.get("NUM_ROUNDS", "200"))
    seed = int(os.environ.get("RF_SEED", "0"))
    params = {**DEFAULT_PARAMS, **json.loads(os.environ.get("XGB_PARAMS") or "{}"), "seed": seed}

    table = pd.read_parquet(train_path)
    features = [c for c in table.columns if c not in (target, id_col)]
    x = table[features].to_numpy(dtype=float)
    y = table[target].to_numpy()
    order = np.random.default_rng(seed).permutation(len(table))
    cut = int(0.8 * len(table))
    tr, va = order[:cut], order[cut:]
    dtrain = xgb.DMatrix(x[tr], label=y[tr], feature_names=features)
    dvalid = xgb.DMatrix(x[va], label=y[va], feature_names=features)
    history: dict = {}
    booster = xgb.train(params, dtrain, rounds, evals=[(dtrain, "train"), (dvalid, "valid")],
                        evals_result=history, verbose_eval=False)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(model_path)
    valid_pred = booster.predict(dvalid) >= 0.5
    results = {
        "features": features, "target": target, "rows": {"train": len(tr), "valid": len(va)},
        "params": params, "rounds": rounds, "xgboost": xgb.__version__,
        "logloss": {"train": history["train"]["logloss"][-1], "valid": history["valid"]["logloss"][-1]},
        "valid_accuracy": float((valid_pred == y[va].astype(bool)).mean()),
        "model_sha256": sha256(model_path),
    }
    write_report(summary_path, {"train": train_path}, results, [])
    print(f"trained {rounds} rounds on {len(tr)} rows; valid accuracy {results['valid_accuracy']:.4f}")
