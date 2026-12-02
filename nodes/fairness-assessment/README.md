# fairness-assessment

Group fairness of binary decisions: rates per group, demographic parity and equalized odds differences, checked against limits.

**Scenarios:** [Third-party assessment](../../README.md#scenario-1)

Third-party assessment (scenario 1): the sensitive attributes arrive as their own
input and reach only this node, never the model under test. The node is
model-agnostic (it reads predictions), so the same versioned procedure applies to
every customer model. A rerun with other groups needs no new inference.

Inputs: predictions (id, label, pred) and sensitive attributes (id plus one column
per attribute), joined on id. SENSITIVE_COLUMNS selects attributes (default: all).

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions` | `PREDICTIONS` | `/data/in/predictions.parquet` | predictions schema (binary) |
| `sensitive` | `SENSITIVE` | `/data/in/sensitive.parquet` | id plus one column per sensitive attribute; reaches only this node |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `fairness` | `FAIRNESS` | `/data/out/fairness.json` | rates per group, differences, checks |
| `fairness_plot` | `FAIRNESS_PLOT` | `/data/out/selection_rates.png` | selection rate per group |

## Parameters (env vars)

- `SENSITIVE_COLUMNS`: attributes to assess (default: all)
- `DP_DIFF_MAX`: largest demographic parity difference (0.1)
- `EO_DIFF_MAX`: largest equalized odds difference (0.1)
- `MIN_GROUP_SIZE`: smallest group with reliable rates (30)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env PREDICTIONS=<path> --env SENSITIVE=<path> --env FAIRNESS=<path> --env FAIRNESS_PLOT=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
