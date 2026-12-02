# xgboost-train

Train a gradient-boosted tree classifier (XGBoost) on a tabular training table.

**Scenarios:** [Release gate](../../README.md#scenario-3)

Release gate (scenario 3): the retraining step of a pipeline whose model only ships
after the assessment nodes downstream have passed. The model is written in
XGBoost's own JSON format (portable across versions and languages, no pickle).

Columns: every column except TARGET and ID_COLUMN is a feature (numeric).
A seeded 80/20 split gives the validation figures in the training summary.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `train` | `TRAIN` | `/data/in/train.parquet` | training table: features, label, id |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `model` | `MODEL` | `/data/out/model.json` | the model in XGBoost's JSON format |
| `training_summary` | `SUMMARY` | `/data/out/training_summary.json` | parameters, validation figures, model hash |

## Parameters (env vars)

- `TARGET`: label column (label)
- `ID_COLUMN`: id column, not a feature (id)
- `NUM_ROUNDS`: boosting rounds (200)
- `XGB_PARAMS`: JSON object merged into the default parameters
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env TRAIN=<path> --env MODEL=<path> --env SUMMARY=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
