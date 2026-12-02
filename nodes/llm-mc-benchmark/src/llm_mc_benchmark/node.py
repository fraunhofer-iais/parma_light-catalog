"""Multiple-choice benchmark of a causal language model by log-likelihood scoring
(the method of lm-evaluation-harness for ARC, HellaSwag, MMLU-style tasks).

Model selection campaign (scenario 2): an organisation compares small open LLMs for
an internal use case. Model and benchmark data are both pinned by reproflow and built
into the image, so the result can be reproduced offline, years later, bit for bit.

Benchmark format: Parquet rows with question, choices (text list, label list) and
answerKey (the ARC layout; the pinned dataset is allenai/ai2_arc, ARC-Easy test).
For each question every choice is scored as the sum of its token log-probabilities
after "Question: ...\\nAnswer:"; acc picks the highest sum, acc_norm the highest per
byte. Output: report (results.metrics) and per-item predictions (predictions schema).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NODE, VERSION = "llm-mc-benchmark", "0.1.0"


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


def choice_logprob(model, tokenizer, context: str, continuation: str) -> float:
    ctx = tokenizer(context, return_tensors="pt").input_ids
    full = tokenizer(context + continuation, return_tensors="pt").input_ids
    n_ctx = ctx.shape[1]
    with torch.inference_mode():
        logprobs = torch.log_softmax(model(full).logits[0, :-1].double(), dim=-1)
    targets = full[0, 1:]
    return float(logprobs[n_ctx - 1:].gather(1, targets[n_ctx - 1:, None]).sum())


def main() -> None:
    model_dir = os.environ["LLM_DIR"]          # pinned model snapshot (set by the node's wrapper)
    bench_dir = Path(os.environ["BENCHMARK_DIR"])  # pinned benchmark dataset
    report_path = env_path("BENCHMARK", "/data/out/benchmark.json")
    pred_path = env_path("PREDICTIONS", "/data/out/predictions.parquet")
    split_glob = os.environ.get("SPLIT_GLOB", "ARC-Easy/test-*.parquet")
    limit = int(os.environ.get("LIMIT", "0"))
    limits = json.loads(os.environ.get("THRESHOLDS") or "{}")

    torch.manual_seed(int(os.environ.get("RF_SEED", "0")))
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()

    files = sorted(bench_dir.glob(split_glob))
    if not files:
        raise SystemExit(f"no benchmark files match {split_glob!r}")
    items = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if limit:
        items = items.iloc[:limit]
    rows = []
    for item in items.itertuples():
        texts, keys = list(item.choices["text"]), list(item.choices["label"])
        context = f"Question: {item.question}\nAnswer:"
        lp = [choice_logprob(model, tokenizer, context, " " + t) for t in texts]
        norm = [v / len((" " + t).encode()) for v, t in zip(lp, texts)]
        rows.append({"id": item.id, "label": keys.index(item.answerKey), "pred": int(max(range(len(lp)), key=lp.__getitem__)),
                     "pred_norm": int(max(range(len(norm)), key=norm.__getitem__)), "n_choices": len(texts)})
    preds = pd.DataFrame(rows)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(pred_path, index=False)

    metrics = {"accuracy": float((preds["pred"] == preds["label"]).mean()),
               "accuracy_norm": float((preds["pred_norm"] == preds["label"]).mean()),
               "chance": float((1 / preds["n_choices"]).mean())}
    checks = [check(f"{m} >= {lim}", metrics.get(m, -1) >= lim, metrics.get(m), lim) for m, lim in limits.items()]
    results = {"metrics": metrics, "items": len(preds), "files": [f.relative_to(bench_dir).as_posix() for f in files],
               "model_type": model.config.model_type, "parameters": sum(p.numel() for p in model.parameters())}
    write_report(report_path, {}, results, checks)
    print(f"{len(preds)} items: accuracy {metrics['accuracy']:.4f}, accuracy_norm {metrics['accuracy_norm']:.4f} "
          f"(chance {metrics['chance']:.4f})")
