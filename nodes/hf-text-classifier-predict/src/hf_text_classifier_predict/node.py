"""Text classification with a pinned Hugging Face transformer: an evaluation set in,
predictions out.

Model selection campaign (scenario 2): one image per candidate model (the model is
pinned and built in), all reading the same evaluation set and writing the same
predictions schema; swapping the candidate is a node replacement in the workflow,
not a code change. CPU inference, deterministic algorithms, offline.

Input: Parquet with id, text (and label). LABEL_MAP: optional JSON mapping the
model's label names to dataset labels, e.g. {"NEGATIVE": 0, "POSITIVE": 1}
(default: the model's class index is the label).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NODE, VERSION = "hf-text-classifier-predict", "0.1.0"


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
    model_dir = os.environ["HF_MODEL_DIR"]  # the pinned model snapshot (set by the node's wrapper)
    data_path = env_path("DATA", "/data/in/eval.parquet")
    out_path = env_path("PREDICTIONS", "/data/out/predictions.parquet")
    batch_size = int(os.environ.get("BATCH_SIZE", "32"))
    max_length = int(os.environ.get("MAX_LENGTH", "256"))
    label_map = json.loads(os.environ.get("LABEL_MAP") or "{}")

    torch.manual_seed(int(os.environ.get("RF_SEED", "0")))
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    to_label = {i: label_map.get(name, i) for i, name in id2label.items()}

    table = pd.read_parquet(data_path)
    probs = []
    with torch.inference_mode():
        for start in range(0, len(table), batch_size):
            batch = tokenizer(table["text"].iloc[start:start + batch_size].tolist(), truncation=True,
                              max_length=max_length, padding=True, return_tensors="pt")
            probs.append(torch.softmax(model(**batch).logits, dim=-1).numpy())
    proba = np.concatenate(probs)
    out = pd.DataFrame({"id": table["id"], "pred": [to_label[i] for i in proba.argmax(axis=1)]})
    if proba.shape[1] == 2:
        positive = next(i for i, lab in to_label.items() if lab == 1) if 1 in to_label.values() else 1
        out["score"] = proba[:, positive].astype(float)
    else:
        for i in range(proba.shape[1]):
            out[f"proba_{to_label[i]}"] = proba[:, i].astype(float)
    if "label" in table.columns:
        out["label"] = table["label"].to_numpy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"{len(out)} predictions with {model.config.name_or_path or 'the pinned model'} -> {out_path}")
