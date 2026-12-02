# hf-text-classifier-predict

Text classification with a pinned Hugging Face transformer: an evaluation set in, predictions out.

**Scenarios:** [Model selection campaign](../../README.md#scenario-2)

Model selection campaign (scenario 2): one image per candidate model (the model is
pinned and built in), all reading the same evaluation set and writing the same
predictions schema; swapping the candidate is a node replacement in the workflow,
not a code change. CPU inference, deterministic algorithms, offline.

Input: Parquet with id, text (and label). LABEL_MAP: optional JSON mapping the
model's label names to dataset labels, e.g. {"NEGATIVE": 0, "POSITIVE": 1}
(default: the model's class index is the label).

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `data` | `DATA` | `/data/in/eval.parquet` | id, text, label |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions` | `PREDICTIONS` | `/data/out/predictions.parquet` | predictions schema |

## Parameters (env vars)

- `BATCH_SIZE`: texts per batch (32)
- `MAX_LENGTH`: tokens per text (256)
- `LABEL_MAP`: JSON from model label names to dataset labels
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env DATA=<path> --env PREDICTIONS=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
