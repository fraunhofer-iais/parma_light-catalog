# shap-explanations

Global feature attributions (SHAP values) of a tree model on a data sample.

**Scenarios:** [Release gate](../../README.md#scenario-3), [Third-party assessment](../../README.md#scenario-1)

Release gate (scenario 3): every model version documents which features drive its
decisions, so a reviewer sees when a retrained model starts relying on something new
(e.g. a proxy of a sensitive attribute). Also part of a third-party assessment of
tree models (scenario 1).

Input: an XGBoost model (JSON) and a table with the model's features. Output: mean
|SHAP| per feature (ranked), the direction of each feature's effect, and a bar chart.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `model` | `MODEL` | `/data/in/model.json` | XGBoost model (JSON) |
| `data` | `DATA` | `/data/in/data.parquet` | table with the model's features |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `explanations` | `EXPLANATIONS` | `/data/out/explanations.json` | mean |SHAP| per feature, rank, direction, checks |
| `importance_plot` | `IMPORTANCE_PLOT` | `/data/out/importance.png` | feature importance chart |

## Parameters (env vars)

- `SAMPLE_SIZE`: rows explained (500)
- `WATCH_FEATURES`: features that must not be among the top MAX_RANK (e.g. proxies)
- `MAX_RANK`: see WATCH_FEATURES (3)
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env MODEL=<path> --env DATA=<path> --env EXPLANATIONS=<path> --env IMPORTANCE_PLOT=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
