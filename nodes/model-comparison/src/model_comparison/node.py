"""Paired comparison of two models on the same examples: McNemar's test and a paired
bootstrap interval of the accuracy difference.

Model selection campaign (scenario 2): is candidate B really better than A on this
evaluation set, or is the difference within noise? Release gate (scenario 3): the new
version must not be significantly worse than the one in production.

Inputs: two prediction tables (predictions schema) over the same ids.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

NODE, VERSION = "model-comparison", "0.1.0"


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
    a_path = env_path("PREDICTIONS_A", "/data/in/predictions_a.parquet")
    b_path = env_path("PREDICTIONS_B", "/data/in/predictions_b.parquet")
    report_path = env_path("COMPARISON", "/data/out/comparison.json")
    alpha = float(os.environ.get("ALPHA", "0.05"))
    n_boot = int(os.environ.get("BOOTSTRAP", "2000"))
    seed = int(os.environ.get("RF_SEED", "0"))
    # "not_worse": B may not be significantly worse than A (release gate); "better": B must be significantly better
    require = os.environ.get("REQUIRE", "not_worse")

    a, b = pd.read_parquet(a_path), pd.read_parquet(b_path)
    df = a[["id", "label", "pred"]].merge(b[["id", "label", "pred"]], on="id", suffixes=("_a", "_b"))
    if len(df) < max(len(a), len(b)):
        raise SystemExit(f"the predictions cover different examples ({len(a)} and {len(b)} rows, {len(df)} shared ids)")
    if (df["label_a"] != df["label_b"]).any():
        raise SystemExit("the two prediction tables disagree on the true labels")
    ca, cb = (df["pred_a"] == df["label_a"]).to_numpy(), (df["pred_b"] == df["label_a"]).to_numpy()
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())  # only A right, only B right
    if n01 + n10 < 25:
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        test = "mcnemar_exact"
    else:
        p = float(chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1))
        test = "mcnemar_chi2_corrected"
    rng = np.random.default_rng(seed)
    diffs = [cb[idx].mean() - ca[idx].mean() for idx in (rng.integers(0, len(df), len(df)) for _ in range(n_boot))]
    diff = float(cb.mean() - ca.mean())
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    significant = p < alpha
    results = {"n": len(df), "accuracy": {"a": float(ca.mean()), "b": float(cb.mean())}, "difference_b_minus_a": diff,
               "ci95": ci, "discordant": {"only_a_correct": n01, "only_b_correct": n10}, "test": test,
               "p_value": float(p), "alpha": alpha}
    if require == "better":
        checks = [check("B significantly better than A", significant and diff > 0, float(p), alpha)]
    else:
        checks = [check("B not significantly worse than A", not (significant and diff < 0), float(p), alpha)]
    write_report(report_path, {"predictions_a": a_path, "predictions_b": b_path}, results, checks)
    print(f"accuracy A={ca.mean():.4f} B={cb.mean():.4f} diff={diff:+.4f} CI95=[{ci[0]:+.4f}, {ci[1]:+.4f}] p={p:.4g}")
