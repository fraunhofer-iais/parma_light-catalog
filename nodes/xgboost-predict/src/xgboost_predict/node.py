"""Batch inference with an XGBoost model: a table in, predictions in this repository's
predictions schema out.

Release gate (scenario 3): predictions of the freshly trained model on the held-out set.
Compute-to-data (scenario 4): the model travels to the site, the data never leaves it.

Predictions schema (what classification-metrics, calibration-assessment,
fairness-assessment and model-comparison read): id, pred, score (probability of
the positive class), label (if the input table has TARGET).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import xgboost as xgb

NODE, VERSION = "xgboost-predict", "0.1.0"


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
    model_path = env_path("MODEL", "/data/in/model.json")
    data_path = env_path("DATA", "/data/in/data.parquet")
    out_path = env_path("PREDICTIONS", "/data/out/predictions.parquet")
    target = os.environ.get("TARGET", "label")
    id_col = os.environ.get("ID_COLUMN", "id")
    threshold = float(os.environ.get("THRESHOLD", "0.5"))

    booster = xgb.Booster()
    booster.load_model(model_path)
    features = booster.feature_names
    table = pd.read_parquet(data_path)
    missing = [f for f in features if f not in table.columns]
    if missing:
        raise SystemExit(f"the data lacks the model's features {missing}")
    score = booster.predict(xgb.DMatrix(table[features].to_numpy(dtype=float), feature_names=features))
    out = pd.DataFrame({"id": table[id_col] if id_col in table.columns else range(len(table)),
                        "pred": (score >= threshold).astype(int), "score": score.astype(float)})
    if target in table.columns:
        out["label"] = table[target].to_numpy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"{len(out)} predictions (threshold {threshold}) -> {out_path}")
