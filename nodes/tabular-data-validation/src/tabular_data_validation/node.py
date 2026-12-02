"""Validate a new tabular data batch against a column schema and a reference batch.

Release gate (scenario 3): a new training batch must pass before retraining starts.
Compute-to-data (scenario 4): a site checks its local data before any model touches it.

Checks per column: present, missing fraction, value range (numbers), known values
(categories), and drift against the reference as population stability index (PSI).
The report's `passed` is the gate decision; the node itself always exits 0 when it
could check, so the workflow (not a crash) decides what happens next.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

NODE, VERSION = "tabular-data-validation", "0.1.0"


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


def psi(reference: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """Population stability index over the reference's quantile bins."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-6, None)
    cur = np.clip(np.histogram(new, edges)[0] / len(new), 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def main() -> None:
    data_path = env_path("DATA", "/data/in/data.parquet")
    reference_path = env_path("REFERENCE", "/data/in/reference.parquet")
    schema_path = env_path("SCHEMA", "/data/in/schema.json")
    report_path = env_path("REPORT", "/data/out/report.json")
    max_missing = float(os.environ.get("MAX_MISSING_FRACTION", "0.05"))
    psi_max = float(os.environ.get("DRIFT_PSI_MAX", "0.2"))

    data = pd.read_parquet(data_path)
    reference = pd.read_parquet(reference_path)
    schema = json.loads(schema_path.read_text())

    checks, columns = [], {}
    for col, spec in schema["columns"].items():
        info: dict = {}
        columns[col] = info
        checks.append(check(f"{col}: present", col in data.columns))
        if col not in data.columns:
            continue
        values = data[col]
        info["missing_fraction"] = missing = float(values.isna().mean())
        if not spec.get("nullable", False):
            checks.append(check(f"{col}: missing fraction", missing <= max_missing, missing, max_missing))
        kind = spec["type"]
        if kind == "number":
            v = values.dropna().astype(float)
            info.update(min=float(v.min()), max=float(v.max()), mean=float(v.mean()), std=float(v.std()))
            if "min" in spec:
                checks.append(check(f"{col}: minimum", info["min"] >= spec["min"], info["min"], spec["min"]))
            if "max" in spec:
                checks.append(check(f"{col}: maximum", info["max"] <= spec["max"], info["max"], spec["max"]))
            if col in reference.columns:
                info["psi"] = d = psi(reference[col].dropna().astype(float).to_numpy(), v.to_numpy())
                checks.append(check(f"{col}: drift (PSI)", d <= psi_max, d, psi_max))
        elif kind == "category":
            unknown = sorted(set(values.dropna().astype(str)) - {str(x) for x in spec["values"]})
            info["unknown_values"] = unknown
            checks.append(check(f"{col}: known values", not unknown, unknown, spec["values"]))
        elif kind == "id":
            info["duplicates"] = dup = int(values.duplicated().sum())
            checks.append(check(f"{col}: unique", dup == 0, dup, 0))
        else:
            raise SystemExit(f"schema: column {col!r} has unknown type {kind!r} (number, category, id)")

    results = {"rows": len(data), "reference_rows": len(reference), "columns": columns,
               "unexpected_columns": sorted(set(data.columns) - set(schema["columns"]))}
    write_report(report_path, {"data": data_path, "reference": reference_path, "schema": schema_path}, results, checks)
    failed = [c["name"] for c in checks if not c["passed"]]
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
