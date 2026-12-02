"""Global feature attributions (SHAP values) of a tree model on a data sample.

Release gate (scenario 3): every model version documents which features drive its
decisions, so a reviewer sees when a retrained model starts relying on something new
(e.g. a proxy of a sensitive attribute). Also part of a third-party assessment of
tree models (scenario 1).

Input: an XGBoost model (JSON) and a table with the model's features. Output: mean
|SHAP| per feature (ranked), the direction of each feature's effect, and a bar chart.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import xgboost as xgb  # noqa: E402

NODE, VERSION = "shap-explanations", "0.1.0"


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
    report_path = env_path("EXPLANATIONS", "/data/out/explanations.json")
    plot_path = env_path("IMPORTANCE_PLOT", "/data/out/importance.png")
    sample = int(os.environ.get("SAMPLE_SIZE", "500"))
    seed = int(os.environ.get("RF_SEED", "0"))
    watched = [f for f in os.environ.get("WATCH_FEATURES", "").split(",") if f]  # e.g. proxies of a sensitive attribute
    max_rank = int(os.environ.get("MAX_RANK", "3"))

    booster = xgb.Booster()
    booster.load_model(model_path)
    features = booster.feature_names
    table = pd.read_parquet(data_path)
    x = table[features].sample(n=min(sample, len(table)), random_state=seed)
    values = np.asarray(shap.TreeExplainer(booster).shap_values(x))
    mean_abs = np.abs(values).mean(axis=0)
    ranking = sorted(zip(features, mean_abs), key=lambda t: -t[1])
    direction = {f: float(np.corrcoef(x[f], values[:, i])[0, 1]) if x[f].std() > 0 else 0.0
                 for i, f in enumerate(features)}

    fig, ax = plt.subplots(figsize=(5, 0.35 * len(features) + 1))
    ax.barh([f for f, _ in ranking][::-1], [v for _, v in ranking][::-1])
    ax.set(xlabel="mean |SHAP value|", title="Global feature importance")
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=120, metadata={"Software": None})

    rank = {f: i + 1 for i, (f, _) in enumerate(ranking)}
    checks = [check(f"{f}: not among the top {max_rank} features", rank.get(f, len(features) + 1) > max_rank,
                    rank.get(f), max_rank) for f in watched]
    results = {"n_explained": len(x), "shap": shap.__version__,
               "importance": [{"feature": f, "mean_abs_shap": float(v), "rank": rank[f],
                               "direction": direction[f]} for f, v in ranking]}
    write_report(report_path, {"model": model_path, "data": data_path}, results, checks)
    print("top features: " + ", ".join(f"{f} ({v:.3f})" for f, v in ranking[:5]))
