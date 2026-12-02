"""Image classification with a pretrained torchvision ResNet-18 (ImageNet weights,
pinned by URL and sha256): an image directory in, predictions out.

Third-party assessment (scenario 1): stands for the customer's vision model in a
robustness assessment; it reads the clean set and every corrupted set produced by
image-corruptions, and classification-metrics turns each into accuracy per severity.
Model selection (scenario 2): one candidate architecture among several.

Input: a directory of images plus optional labels.parquet (file, label as ImageNet
class index). Output: predictions schema (id = file name, pred, score = top-1
probability, label) plus the top-5 classes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms

NODE, VERSION = "torchvision-classifier-predict", "0.1.0"
PREPROCESS = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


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
    weights = os.environ["WEIGHTS_FILE"]  # pinned weights (set by the node's wrapper)
    images_path = env_path("IMAGES", "/data/in/images")
    out_path = env_path("PREDICTIONS", "/data/out/predictions.parquet")
    batch_size = int(os.environ.get("BATCH_SIZE", "16"))

    torch.manual_seed(int(os.environ.get("RF_SEED", "0")))
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model = models.resnet18(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()

    files = sorted(p for p in images_path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    rows = []
    with torch.inference_mode():
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            x = torch.stack([PREPROCESS(Image.open(f).convert("RGB")) for f in chunk])
            proba = torch.softmax(model(x), dim=-1)
            top = proba.topk(5, dim=-1)
            for f, p, i in zip(chunk, top.values, top.indices):
                rows.append({"id": f.name, "pred": int(i[0]), "score": float(p[0]), "top5": [int(k) for k in i]})
    out = pd.DataFrame(rows)
    labels = images_path / "labels.parquet"
    if labels.exists():
        out = out.merge(pd.read_parquet(labels).rename(columns={"file": "id"})[["id", "label"]], on="id", how="left")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"{len(out)} images classified -> {out_path}")
