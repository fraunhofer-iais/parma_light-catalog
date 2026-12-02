"""Calibration of predicted probabilities: expected/maximum calibration error, Brier
score and a reliability diagram.

Third-party assessment (scenario 1): a credit or triage model whose scores are read
as probabilities must be calibrated, not only accurate. Release gate (scenario 3):
calibration error must stay below a limit for every new version.

Binary predictions (score column): calibration of the positive-class probability.
Multi-class (proba_<k> columns): top-label calibration (confidence of the predicted
class vs. its accuracy).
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

NODE, VERSION = "calibration-assessment", "0.1.0"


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
    report_path = env_path("CALIBRATION", "/data/out/calibration.json")
    plot_path = env_path("RELIABILITY_PLOT", "/data/out/reliability.png")
    n_bins = int(os.environ.get("BINS", "15"))
    ece_max = float(os.environ.get("ECE_MAX", "0.05"))

    df = pd.read_parquet(pred_path)
    y = df["label"].to_numpy()
    proba_cols = sorted((c for c in df.columns if c.startswith("proba_")), key=lambda c: int(c.split("_")[1]))
    if "score" in df.columns:
        mode, conf, hit = "binary", df["score"].to_numpy(), (y == 1).astype(float)
        brier = float(np.mean((conf - hit) ** 2))
    elif proba_cols:
        proba = df[proba_cols].to_numpy()
        mode, conf, hit = "top_label", proba.max(axis=1), (proba.argmax(axis=1) == y).astype(float)
        brier = float(np.mean(np.sum((proba - np.eye(proba.shape[1])[y]) ** 2, axis=1)))
    else:
        raise SystemExit("predictions have neither score nor proba_<k> columns: nothing to calibrate")

    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    bins, ece, mce = [], 0.0, 0.0
    for b in range(n_bins):
        mask = which == b
        if not mask.any():
            continue
        gap = abs(hit[mask].mean() - conf[mask].mean())
        ece += mask.mean() * gap
        mce = max(mce, gap)
        bins.append({"lower": float(edges[b]), "upper": float(edges[b + 1]), "count": int(mask.sum()),
                     "confidence": float(conf[mask].mean()), "frequency": float(hit[mask].mean())})

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.plot([b["confidence"] for b in bins], [b["frequency"] for b in bins], "o-")
    ax.set(xlabel="predicted probability", ylabel="observed frequency", xlim=(0, 1), ylim=(0, 1),
           title=f"Reliability ({mode}), ECE={ece:.3f}")
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=120, metadata={"Software": None})  # no version string: same bytes on rebuilds

    results = {"mode": mode, "n": len(df), "ece": float(ece), "mce": float(mce), "brier": brier, "bins": bins}
    write_report(report_path, {"predictions": pred_path}, results, [check("ECE", ece <= ece_max, float(ece), ece_max)])
    print(f"{mode}: ECE={ece:.4f} MCE={mce:.4f} Brier={brier:.4f}")
