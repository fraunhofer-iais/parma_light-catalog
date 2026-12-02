"""Seed variability of a result: mean, standard deviation and confidence interval of
metrics over repeated runs that differ only in their seed.

Model selection campaign (scenario 2): a candidate is only "better" if the gap exceeds
its run-to-run spread. Release gate (scenario 3): the training must be seed-stable
before its result is trusted. The repeated runs themselves are orchestration (a
fan-out over seeds); this node evaluates them.

Input: a directory with one report per run (this repository's report envelope, e.g.
from classification-metrics), metrics read from results.metrics. METRICS selects
which (default: all); CV_MAX is the largest acceptable coefficient of variation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

NODE, VERSION = "seed-variability", "0.1.0"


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
    runs_path = env_path("RUNS", "/data/in/runs")
    report_path = env_path("VARIABILITY", "/data/out/variability.json")
    wanted = [m for m in os.environ.get("METRICS", "").split(",") if m]
    cv_max = float(os.environ.get("CV_MAX", "0.02"))

    files = sorted(runs_path.glob("*.json"))
    if len(files) < 2:
        raise SystemExit(f"{runs_path}: needs reports of at least two runs, found {len(files)}")
    runs = {f.stem: json.loads(f.read_text())["results"]["metrics"] for f in files}
    names = wanted or sorted(set.intersection(*(set(m) for m in runs.values())))

    results, checks = {"runs": sorted(runs), "n": len(runs), "metrics": {}}, []
    for name in names:
        values = np.array([runs[r][name] for r in sorted(runs)], dtype=float)
        mean, std = float(values.mean()), float(values.std(ddof=1))
        half = float(stats.t.ppf(0.975, len(values) - 1) * std / np.sqrt(len(values)))
        cv = std / abs(mean) if mean else float("inf")
        results["metrics"][name] = {"values": values.tolist(), "mean": mean, "std": std, "min": float(values.min()),
                                    "max": float(values.max()), "ci95_of_mean": [mean - half, mean + half], "cv": cv}
        checks.append(check(f"{name}: coefficient of variation", cv <= cv_max, cv, cv_max))
    write_report(report_path, {"runs": runs_path}, results, checks)
    print("; ".join(f"{n}: {m['mean']:.4f} ± {m['std']:.4f} (cv {m['cv']:.3f})" for n, m in results["metrics"].items()))
