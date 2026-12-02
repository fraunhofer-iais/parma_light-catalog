# xgboost-predict

Batch inference with an XGBoost model: a table in, predictions in this repository's predictions schema out.

**Scenarios:** [Release gate](../../README.md#scenario-3), [Compute-to-data](../../README.md#scenario-4)

Release gate (scenario 3): predictions of the freshly trained model on the held-out set.
Compute-to-data (scenario 4): the model travels to the site, the data never leaves it.

Predictions schema (what classification-metrics, calibration-assessment,
fairness-assessment and model-comparison read): id, pred, score (probability of
the positive class), label (if the input table has TARGET).

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `model` | `MODEL` | `/data/in/model.json` | XGBoost model (JSON) |
| `data` | `DATA` | `/data/in/data.parquet` | table with the model's features |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions` | `PREDICTIONS` | `/data/out/predictions.parquet` | predictions schema: id, pred, score, label |

## Parameters (env vars)

- `TARGET`: label column copied into the predictions if present (label)
- `ID_COLUMN`: id column (id)
- `THRESHOLD`: decision threshold on the score (0.5)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env MODEL=<path> --env DATA=<path> --env PREDICTIONS=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
