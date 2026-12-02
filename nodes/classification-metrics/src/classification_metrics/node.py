"""Classification metrics with bootstrap confidence intervals, checked against limits.

Used in every scenario: the testing body's standard performance procedure
(scenario 1), the per-candidate metric of a model selection campaign (2), the
performance gate before a release (3), and the metric computed at a data site (4).
It reads predictions only, so it works for any model and framework.

Input: predictions schema (id, label, pred, and either score for binary problems
or proba_<k> columns). THRESHOLDS: JSON object of lower limits, e.g.
{"accuracy": 0.8, "macro_f1": 0.75}; CHECK_ON = "estimate" or "ci_lower".
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm

NODE, VERSION = "classification-metrics", "0.1.0"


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


def scores(y, pred, score, proba) -> dict:
    out = {"accuracy": skm.accuracy_score(y, pred), "balanced_accuracy": skm.balanced_accuracy_score(y, pred),
           "macro_f1": skm.f1_score(y, pred, average="macro", zero_division=0)}
    if score is not None and len(np.unique(y)) == 2:
        out["roc_auc"] = skm.roc_auc_score(y, score)
        out["average_precision"] = skm.average_precision_score(y, score)
    elif proba is not None and len(np.unique(y)) > 2:
        out["roc_auc_ovr"] = skm.roc_auc_score(y, proba, multi_class="ovr")
    return {k: float(v) for k, v in out.items()}


def main() -> None:
    pred_path = env_path("PREDICTIONS", "/data/in/predictions.parquet")
    report_path = env_path("METRICS", "/data/out/metrics.json")
    n_boot = int(os.environ.get("BOOTSTRAP", "1000"))
    seed = int(os.environ.get("RF_SEED", "0"))
    limits = json.loads(os.environ.get("THRESHOLDS") or "{}")
    check_on = os.environ.get("CHECK_ON", "estimate")

    df = pd.read_parquet(pred_path)
    if "label" not in df.columns:
        raise SystemExit("predictions have no label column: metrics need the true labels")
    y, pred = df["label"].to_numpy(), df["pred"].to_numpy()
    score = df["score"].to_numpy() if "score" in df.columns else None
    proba_cols = sorted((c for c in df.columns if c.startswith("proba_")), key=lambda c: int(c.split("_")[1]))
    proba = df[proba_cols].to_numpy() if proba_cols else None

    point = scores(y, pred, score, proba)
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        if len(np.unique(y[idx])) < len(np.unique(y)):
            continue  # a resample without some class: AUC undefined
        for k, v in scores(y[idx], pred[idx], None if score is None else score[idx],
                           None if proba is None else proba[idx]).items():
            boot[k].append(v)
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items() if v}

    labels = sorted(np.unique(np.concatenate([y, pred])).tolist())
    p, r, f, s = skm.precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    results = {"n": len(df), "metrics": point, "ci95": ci, "bootstrap": n_boot,
               "per_class": {str(lab): {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                             for i, lab in enumerate(labels)},
               "confusion_matrix": {"labels": labels, "matrix": skm.confusion_matrix(y, pred, labels=labels).tolist()}}
    checks = []
    for name, limit in limits.items():
        if name not in point:
            checks.append(check(f"{name} >= {limit}", False, "not computed for these predictions", limit))
            continue
        value = ci[name][0] if check_on == "ci_lower" and name in ci else point[name]
        checks.append(check(f"{name} ({check_on}) >= {limit}", value >= limit, value, limit))
    write_report(report_path, {"predictions": pred_path}, results, checks)
    print(", ".join(f"{k}={v:.4f}" for k, v in point.items()))
