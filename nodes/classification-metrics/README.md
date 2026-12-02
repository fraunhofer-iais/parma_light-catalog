# classification-metrics

Classification metrics with bootstrap confidence intervals, checked against limits.

**Scenarios:** [Third-party assessment](../../README.md#scenario-1), [Model selection campaign](../../README.md#scenario-2), [Release gate](../../README.md#scenario-3), [Compute-to-data](../../README.md#scenario-4)

Used in every scenario: the testing body's standard performance procedure
(scenario 1), the per-candidate metric of a model selection campaign (2), the
performance gate before a release (3), and the metric computed at a data site (4).
It reads predictions only, so it works for any model and framework.

Input: predictions schema (id, label, pred, and either score for binary problems
or proba_<k> columns). THRESHOLDS: JSON object of lower limits, e.g.
{"accuracy": 0.8, "macro_f1": 0.75}; CHECK_ON = "estimate" or "ci_lower".

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions` | `PREDICTIONS` | `/data/in/predictions.parquet` | predictions schema |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `metrics` | `METRICS` | `/data/out/metrics.json` | metrics, 95% intervals, per-class figures, confusion matrix, checks |

## Parameters (env vars)

- `THRESHOLDS`: JSON lower limits, e.g. {"accuracy": 0.8}
- `CHECK_ON`: estimate or ci_lower (estimate)
- `BOOTSTRAP`: bootstrap resamples (1000)
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env PREDICTIONS=<path> --env METRICS=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
