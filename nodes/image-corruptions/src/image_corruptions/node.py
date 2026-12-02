"""Corrupted copies of an image set (noise, blur, brightness, contrast, JPEG) at a given
severity, for robustness testing.

Third-party assessment (scenario 1) and model selection (scenario 2): the same
corruptions at the same severities for every model under test, from a pinned,
seeded procedure. One run produces one severity; a workflow fans out over
severities and feeds each corrupted set to the model's inference node.

Input: a directory of images plus labels.parquet (file, label). Output: the same
layout with corrupted images, so any inference node reads it like the original.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

NODE, VERSION = "image-corruptions", "0.1.0"
# per corruption, the parameter for severities 1..5
LEVELS = {
    "gaussian_noise": [0.04, 0.06, 0.08, 0.09, 0.10],   # std of noise on [0, 1] pixels
    "gaussian_blur": [0.5, 1.0, 1.5, 2.0, 3.0],          # blur radius in pixels
    "brightness": [1.1, 1.2, 1.3, 1.4, 1.5],             # enhancement factor
    "contrast": [0.75, 0.6, 0.45, 0.3, 0.2],             # enhancement factor
    "jpeg": [80, 65, 50, 30, 15],                         # JPEG quality
}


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


def corrupt(img: Image.Image, kind: str, severity: int, rng: np.random.Generator) -> Image.Image:
    level = LEVELS[kind][severity - 1]
    if kind == "gaussian_noise":
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0, level, arr.shape), 0, 1)
        return Image.fromarray((arr * 255).round().astype(np.uint8))
    if kind == "gaussian_blur":
        return img.filter(ImageFilter.GaussianBlur(level))
    if kind == "brightness":
        return ImageEnhance.Brightness(img).enhance(level)
    if kind == "contrast":
        return ImageEnhance.Contrast(img).enhance(level)
    if kind == "jpeg":
        from io import BytesIO
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=level)
        return Image.open(BytesIO(buf.getvalue())).convert("RGB")
    raise SystemExit(f"unknown corruption {kind!r}; one of {sorted(LEVELS)}")


def main() -> None:
    images_path = env_path("IMAGES", "/data/in/images")
    out_path = env_path("CORRUPTED", "/data/out/corrupted")
    kind = os.environ.get("CORRUPTION", "gaussian_noise")
    severity = int(os.environ.get("SEVERITY", "3"))
    seed = int(os.environ.get("RF_SEED", "0"))
    if not 1 <= severity <= 5:
        raise SystemExit("SEVERITY is 1..5")

    rng = np.random.default_rng(seed)
    out_path.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in images_path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    for f in files:  # sorted, one generator: the same noise for the same input on every machine
        corrupt(Image.open(f).convert("RGB"), kind, severity, rng).save(out_path / (f.stem + ".png"))
    labels = images_path / "labels.parquet"
    if labels.exists():
        import pandas as pd
        table = pd.read_parquet(labels)
        table["file"] = table["file"].map(lambda name: Path(name).stem + ".png")
        table.to_parquet(out_path / "labels.parquet", index=False)
    (out_path / "corruption.json").write_text(json.dumps(
        {"node": NODE, "version": VERSION, "corruption": kind, "severity": severity,
         "parameter": LEVELS[kind][severity - 1], "seed": seed, "images": len(files),
         "source": "sha256:" + sha256(images_path)}, indent=2, sort_keys=True) + "\n")
    print(f"{len(files)} images, {kind} severity {severity} -> {out_path}")
