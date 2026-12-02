# text-classifier-predict

Text classification with a model handed in as a channel: a Hugging Face model directory and
an evaluation set in, predictions out (the repository's predictions schema).

**Scenarios:** [Release gate](../../README.md#scenario-3)

Release gate (scenario 3), for a text model: the model comes from the retraining step of the
same workflow ([text-classifier-train](../text-classifier-train)), so it is an input, not a
pinned artifact. [hf-text-classifier-predict](../hf-text-classifier-predict) is the same code
with its candidate model pinned in the image (scenario 2). CPU inference, deterministic
algorithms, offline.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `model` | `MODEL` | `/data/in/model` | model directory: config, weights, tokenizer (`save_pretrained`) |
| `data` | `DATA` | `/data/in/eval.parquet` | evaluation set: id, text (and label) |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions` | `PREDICTIONS` | `/data/out/predictions.parquet` | id, pred, label, score (or `proba_<k>`) |

## Parameters (env vars)

- `BATCH_SIZE`: texts per forward pass (32)
- `MAX_LENGTH`: tokens per text (256)
- `LABEL_MAP`: JSON from the model's label names to dataset labels (default: class index = label)
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env MODEL=/tmp/model --env DATA=../../testdata/reviews/eval.parquet --env PREDICTIONS=/tmp/predictions.parquet
reproflow ship && reproflow export parma
```
