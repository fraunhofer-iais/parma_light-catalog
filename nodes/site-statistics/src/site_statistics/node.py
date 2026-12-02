"""Aggregate statistics of a local dataset that are safe to release: counts, means,
quantiles and histograms, with every cell below a minimum size suppressed.

Compute-to-data (scenario 4): the container goes to the site (a hospital, a plant),
runs next to data that may not leave it, and only this aggregate comes back. Several
sites' outputs can be compared or pooled without anyone seeing a single record.

K_MIN: smallest group or histogram cell that may be released (default 10); smaller
ones are reported as suppressed, never as numbers. GROUP_BY: optional column for
per-group counts and means.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

NODE, VERSION = "site-statistics", "0.1.0"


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
    data_path = env_path("DATA", "/data/in/data.parquet")
    report_path = env_path("STATISTICS", "/data/out/statistics.json")
    k_min = int(os.environ.get("K_MIN", "10"))
    columns = [c for c in os.environ.get("COLUMNS", "").split(",") if c]
    group_by = os.environ.get("GROUP_BY", "")
    bins = int(os.environ.get("BINS", "10"))

    df = pd.read_parquet(data_path)
    columns = columns or [c for c in df.select_dtypes("number").columns if c not in ("id", group_by)]
    suppressed = 0

    def cell(n: int):
        nonlocal suppressed
        if n < k_min:
            suppressed += 1
            return None  # suppressed
        return int(n)

    stats: dict = {}
    for col in columns:
        v = df[col].dropna().astype(float)
        if len(v) < k_min:
            stats[col] = {"n": None}
            suppressed += 1
            continue
        counts, edges = np.histogram(v, bins=bins)
        stats[col] = {"n": int(len(v)), "mean": float(v.mean()), "std": float(v.std()),
                      "quantiles": {q: float(v.quantile(float(q))) for q in ("0.1", "0.25", "0.5", "0.75", "0.9")},
                      "histogram": {"edges": edges.round(6).tolist(), "counts": [cell(int(c)) for c in counts]}}
    groups = {}
    if group_by:
        for g, part in df.groupby(group_by):
            n = cell(len(part))
            groups[str(g)] = {"n": n, "means": {c: float(part[c].mean()) for c in columns} if n else None}
    results = {"rows": cell(len(df)), "k_min": k_min, "columns": stats, "group_by": group_by or None,
               "groups": groups, "suppressed_cells": suppressed}
    checks = [check("dataset itself is at least K_MIN rows", len(df) >= k_min, None, k_min)]
    write_report(report_path, {"data": data_path}, results, checks)
    print(f"{len(columns)} columns, {len(groups)} groups, {suppressed} cells suppressed (k_min={k_min})")
