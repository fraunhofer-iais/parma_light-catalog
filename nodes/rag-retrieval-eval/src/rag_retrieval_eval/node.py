"""Retrieval quality of an embedding model on a corpus with judged queries: recall@k,
MRR and nDCG@10, plus per-query results.

Model selection campaign (scenario 2): an organisation picks the embedding model for
its internal document search (the retrieval half of a RAG system). Each candidate is
one image with its pinned model; the corpus and the judged queries are the
organisation's own and stay the same for every candidate.

Inputs: corpus.parquet (doc_id, text) and queries.parquet (query_id, text,
relevant: list of doc_id). Exact cosine search, no approximate index: the numbers
depend on the model only.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

NODE, VERSION = "rag-retrieval-eval", "0.1.0"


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
    model_dir = os.environ["EMBEDDING_MODEL_DIR"]  # the pinned model snapshot (set by the node's wrapper)
    corpus_path = env_path("CORPUS", "/data/in/corpus.parquet")
    queries_path = env_path("QUERIES", "/data/in/queries.parquet")
    report_path = env_path("RETRIEVAL", "/data/out/retrieval.json")
    per_query_path = env_path("PER_QUERY", "/data/out/per_query.parquet")
    ks = [int(k) for k in os.environ.get("K", "1,5,10").split(",")]
    limits = json.loads(os.environ.get("THRESHOLDS") or "{}")

    torch.manual_seed(int(os.environ.get("RF_SEED", "0")))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model = SentenceTransformer(model_dir, device="cpu")
    corpus, queries = pd.read_parquet(corpus_path), pd.read_parquet(queries_path)
    doc_emb = model.encode(corpus["text"].tolist(), batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    q_emb = model.encode(queries["text"].tolist(), batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    ranking = np.argsort(-(q_emb @ doc_emb.T), axis=1, kind="stable")
    doc_ids = corpus["doc_id"].to_numpy()

    rows = []
    for qi, q in enumerate(queries.itertuples()):
        relevant, ranked = set(q.relevant), doc_ids[ranking[qi]]
        hits = [d in relevant for d in ranked]
        first = next((r + 1 for r, h in enumerate(hits) if h), None)
        dcg = sum(1 / np.log2(r + 2) for r, h in enumerate(hits[:10]) if h)
        ideal = sum(1 / np.log2(r + 2) for r in range(min(len(relevant), 10)))
        row = {"query_id": q.query_id, "first_relevant_rank": first, "rr@10": 1 / first if first and first <= 10 else 0.0,
               "ndcg@10": dcg / ideal if ideal else 0.0, "top10": ranked[:10].tolist()}
        row.update({f"recall@{k}": sum(hits[:k]) / len(relevant) for k in ks})
        rows.append(row)
    per_query = pd.DataFrame(rows)
    per_query_path.parent.mkdir(parents=True, exist_ok=True)
    per_query.to_parquet(per_query_path, index=False)

    metrics = {f"recall@{k}": float(per_query[f"recall@{k}"].mean()) for k in ks}
    metrics.update({"mrr@10": float(per_query["rr@10"].mean()), "ndcg@10": float(per_query["ndcg@10"].mean())})
    checks = [check(f"{m} >= {lim}", metrics.get(m, -1) >= lim, metrics.get(m), lim) for m, lim in limits.items()]
    results = {"metrics": metrics, "queries": len(queries), "documents": len(corpus),
               "embedding_dim": int(doc_emb.shape[1])}
    write_report(report_path, {"corpus": corpus_path, "queries": queries_path}, results, checks)
    print(", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
