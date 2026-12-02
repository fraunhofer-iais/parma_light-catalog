"""A fixed evaluation set cut from a pinned Hugging Face dataset: a seeded sample of one
split as Parquet (id, text, label), with a manifest of the exact source files.

Model selection campaign (scenario 2): every candidate is evaluated on exactly the
same examples, and the campaign can say which dataset revision and which rows those
were. The dataset is pinned by reproflow (commit + sha256 of every file) and built
into the image, so the node needs no network.

Which dataset: the artifact `dataset` in pyproject.toml (`rfpy artifact update`).
SPLIT_GLOB picks its files, TEXT_COLUMN / LABEL_COLUMN its columns, SAMPLE the size.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

NODE, VERSION = "hf-dataset-snapshot", "0.1.0"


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
    source = Path(os.environ["HF_DATASET_DIR"])  # the pinned snapshot (set by the node's wrapper)
    out_path = env_path("EVAL_SET", "/data/out/eval.parquet")
    manifest_path = env_path("MANIFEST", "/data/out/manifest.json")
    split_glob = os.environ.get("SPLIT_GLOB", "**/test-*.parquet")
    text_col = os.environ.get("TEXT_COLUMN", "text")
    label_col = os.environ.get("LABEL_COLUMN", "label")
    sample = int(os.environ.get("SAMPLE", "1000"))
    seed = int(os.environ.get("RF_SEED", "0"))

    files = sorted(source.glob(split_glob))
    if not files:
        raise SystemExit(f"no files match {split_glob!r} in the pinned dataset")
    table = pd.concat([pd.read_parquet(f, columns=[text_col, label_col]) for f in files], ignore_index=True)
    table["id"] = [f"row{i:07d}" for i in range(len(table))]  # position in the pinned split: stable across runs
    total = len(table)
    if sample and sample < len(table):
        table = table.sample(n=sample, random_state=seed).sort_values("id")
    out = table.rename(columns={text_col: "text", label_col: "label"})[["id", "text", "label"]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    results = {"files": [{"path": f.relative_to(source).as_posix(), "sha256": sha256(f)} for f in files],
               "split_glob": split_glob, "rows_in_split": total, "sample": len(out), "seed": seed, "labels": {str(k): int(v) for k, v in out["label"].value_counts().sort_index().items()},
               "eval_set_sha256": sha256(out_path)}
    write_report(manifest_path, {}, results, [])
    print(f"{len(out)} examples from {len(files)} files -> {out_path}")
