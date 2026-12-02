"""Batch inference with any ONNX classifier: a model file and a table in, predictions out.

Third-party assessment (scenario 1): a customer delivers the model as an ONNX file
(exported from scikit-learn, PyTorch, TensorFlow, ...) instead of a container. The
testing body runs it in this fixed, framework-neutral runtime, offline.

Features: FEATURES (comma-separated), else every column except ID_COLUMN and
LABEL_COLUMN, in table order, as float32. Outputs are recognised by shape: a 1-d
integer output is the predicted class, a 2-d float output the class probabilities.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

NODE, VERSION = "onnx-predict", "0.1.0"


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
    model_path = env_path("MODEL", "/data/in/model.onnx")
    data_path = env_path("DATA", "/data/in/data.parquet")
    out_path = env_path("PREDICTIONS", "/data/out/predictions.parquet")
    id_col = os.environ.get("ID_COLUMN", "id")
    label_col = os.environ.get("LABEL_COLUMN", "label")

    table = pd.read_parquet(data_path)
    features = [f for f in os.environ.get("FEATURES", "").split(",") if f] or \
        [c for c in table.columns if c not in (id_col, label_col)]
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1  # same results on any machine
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    feed = {session.get_inputs()[0].name: table[features].to_numpy(dtype=np.float32)}
    labels, proba = None, None
    for value in session.run(None, feed):
        value = np.asarray(value)
        if value.ndim == 2 and value.dtype.kind == "f":
            proba = value
        elif value.ndim == 1:
            labels = value
    if proba is None and labels is None:
        raise SystemExit("the model has neither a class output (1-d) nor a probability output (2-d float)")

    out = pd.DataFrame({"id": table[id_col] if id_col in table.columns else range(len(table))})
    out["pred"] = labels if labels is not None else proba.argmax(axis=1)
    if proba is not None:
        if proba.shape[1] == 2:
            out["score"] = proba[:, 1].astype(float)
        else:
            for k in range(proba.shape[1]):
                out[f"proba_{k}"] = proba[:, k].astype(float)
    if label_col in table.columns:
        out["label"] = table[label_col].to_numpy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"{len(out)} predictions from {model_path.name} ({len(features)} features) -> {out_path}")
