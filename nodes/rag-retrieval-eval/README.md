# rag-retrieval-eval

Retrieval quality of an embedding model on a corpus with judged queries: recall@k, MRR and nDCG@10, plus per-query results.

**Scenarios:** [Model selection campaign](../../README.md#scenario-2)

Model selection campaign (scenario 2): an organisation picks the embedding model for
its internal document search (the retrieval half of a RAG system). Each candidate is
one image with its pinned model; the corpus and the judged queries are the
organisation's own and stay the same for every candidate.

Inputs: corpus.parquet (doc_id, text) and queries.parquet (query_id, text,
relevant: list of doc_id). Exact cosine search, no approximate index: the numbers
depend on the model only.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `corpus` | `CORPUS` | `/data/in/corpus.parquet` | doc_id, text |
| `queries` | `QUERIES` | `/data/in/queries.parquet` | query_id, text, relevant (list of doc_id) |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `retrieval` | `RETRIEVAL` | `/data/out/retrieval.json` | metrics, checks |
| `per_query` | `PER_QUERY` | `/data/out/per_query.parquet` | rank of the first relevant document, top 10 per query |

## Parameters (env vars)

- `K`: cut-offs for recall (1,5,10)
- `THRESHOLDS`: JSON lower limits, e.g. {"recall@5": 0.8}
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env CORPUS=<path> --env QUERIES=<path> --env RETRIEVAL=<path> --env PER_QUERY=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
