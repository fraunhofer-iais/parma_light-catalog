# llm-mc-benchmark

Multiple-choice benchmark of a causal language model by log-likelihood scoring (the method of lm-evaluation-harness for ARC, HellaSwag, MMLU-style tasks).

**Scenarios:** [Model selection campaign](../../README.md#scenario-2)

Model selection campaign (scenario 2): an organisation compares small open LLMs for
an internal use case. Model and benchmark data are both pinned by reproflow and built
into the image, so the result can be reproduced offline, years later, bit for bit.

Benchmark format: Parquet rows with question, choices (text list, label list) and
answerKey (the ARC layout; the pinned dataset is allenai/ai2_arc, ARC-Easy test).
For each question every choice is scored as the sum of its token log-probabilities
after "Question: ...\\nAnswer:"; acc picks the highest sum, acc_norm the highest per
byte. Output: report (results.metrics) and per-item predictions (predictions schema).

## Inputs

_(none: everything it needs is pinned in the image)_

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `benchmark` | `BENCHMARK` | `/data/out/benchmark.json` | accuracy, accuracy_norm, chance, checks |
| `predictions` | `PREDICTIONS` | `/data/out/predictions.parquet` | per item: id, label, pred, pred_norm |

## Parameters (env vars)

- `SPLIT_GLOB`: benchmark files (ARC-Easy/test-*.parquet)
- `LIMIT`: items, 0 = all (0)
- `THRESHOLDS`: JSON lower limits, e.g. {"accuracy": 0.4}
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env BENCHMARK=<path> --env PREDICTIONS=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
