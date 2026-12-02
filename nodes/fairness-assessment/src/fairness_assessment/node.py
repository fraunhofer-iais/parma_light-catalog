"""Group fairness of binary decisions: rates per group, demographic parity and
equalized odds differences, checked against limits.

Third-party assessment (scenario 1): the sensitive attributes arrive as their own
input and reach only this node, never the model under test. The node is
model-agnostic (it reads predictions), so the same versioned procedure applies to
every customer model. A rerun with other groups needs no new inference.

Inputs: predictions (id, label, pred) and sensitive attributes (id plus one column
per attribute), joined on id. SENSITIVE_COLUMNS selects attributes (default: all).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from fairlearn.metrics import (MetricFrame, count, demographic_parity_difference,  # noqa: E402
                               equalized_odds_difference, false_positive_rate, selection_rate,
                               true_positive_rate)
from sklearn.metrics import accuracy_score  # noqa: E402

NODE, VERSION = "fairness-assessment", "0.1.0"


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
    pred_path = env_path("PREDICTIONS", "/data/in/predictions.parquet")
    sens_path = env_path("SENSITIVE", "/data/in/sensitive.parquet")
    report_path = env_path("FAIRNESS", "/data/out/fairness.json")
    plot_path = env_path("FAIRNESS_PLOT", "/data/out/selection_rates.png")
    dp_max = float(os.environ.get("DP_DIFF_MAX", "0.1"))
    eo_max = float(os.environ.get("EO_DIFF_MAX", "0.1"))
    min_group = int(os.environ.get("MIN_GROUP_SIZE", "30"))

    pred = pd.read_parquet(pred_path)
    sens = pd.read_parquet(sens_path)
    if set(pred["label"].unique()) - {0, 1} or set(pred["pred"].unique()) - {0, 1}:
        raise SystemExit("fairness-assessment covers binary decisions (labels and predictions 0/1)")
    df = pred.merge(sens, on="id", how="inner")
    if len(df) < len(pred):
        print(f"note: {len(pred) - len(df)} predictions have no sensitive attributes and are left out")
    attrs = [a for a in os.environ.get("SENSITIVE_COLUMNS", "").split(",") if a] or [c for c in sens.columns if c != "id"]

    results, checks = {"n": len(df), "attributes": {}}, []
    fig, axes = plt.subplots(1, len(attrs), figsize=(4 * len(attrs), 3.5), squeeze=False)
    for ax, attr in zip(axes[0], attrs):
        frame = MetricFrame(metrics={"count": count, "selection_rate": selection_rate, "tpr": true_positive_rate,
                                     "fpr": false_positive_rate, "accuracy": accuracy_score},
                            y_true=df["label"], y_pred=df["pred"], sensitive_features=df[attr].astype(str))
        by_group = {str(g): {k: float(v) for k, v in row.items()} for g, row in frame.by_group.iterrows()}
        dp = float(demographic_parity_difference(df["label"], df["pred"], sensitive_features=df[attr].astype(str)))
        eo = float(equalized_odds_difference(df["label"], df["pred"], sensitive_features=df[attr].astype(str)))
        small = sorted(g for g, m in by_group.items() if m["count"] < min_group)
        results["attributes"][attr] = {"by_group": by_group, "demographic_parity_difference": dp,
                                       "equalized_odds_difference": eo, "groups_below_min_size": small}
        checks += [check(f"{attr}: demographic parity difference", dp <= dp_max, dp, dp_max),
                   check(f"{attr}: equalized odds difference", eo <= eo_max, eo, eo_max),
                   check(f"{attr}: every group has >= {min_group} cases", not small, small, min_group)]
        groups = sorted(by_group)
        ax.bar(groups, [by_group[g]["selection_rate"] for g in groups])
        ax.set(title=f"{attr} (DP diff {dp:.3f})", ylabel="selection rate", ylim=(0, 1))
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=120, metadata={"Software": None})
    write_report(report_path, {"predictions": pred_path, "sensitive": sens_path}, results, checks)
    print("; ".join(f"{a}: DP diff {r['demographic_parity_difference']:.3f}, EO diff {r['equalized_odds_difference']:.3f}"
                    for a, r in results["attributes"].items()))
