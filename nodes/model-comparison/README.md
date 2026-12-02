# model-comparison

Paired comparison of two models on the same examples: McNemar's test and a paired bootstrap interval of the accuracy difference.

**Scenarios:** [Model selection campaign](../../README.md#scenario-2), [Release gate](../../README.md#scenario-3)

Model selection campaign (scenario 2): is candidate B really better than A on this
evaluation set, or is the difference within noise? Release gate (scenario 3): the new
version must not be significantly worse than the one in production.

Inputs: two prediction tables (predictions schema) over the same ids.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions_a` | `PREDICTIONS_A` | `/data/in/predictions_a.parquet` | baseline / model in production |
| `predictions_b` | `PREDICTIONS_B` | `/data/in/predictions_b.parquet` | candidate, same ids |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `comparison` | `COMPARISON` | `/data/out/comparison.json` | accuracies, difference with interval, test, check |

## Parameters (env vars)

- `REQUIRE`: not_worse (release gate) or better (selection) (not_worse)
- `ALPHA`: significance level (0.05)
- `BOOTSTRAP`: bootstrap resamples (2000)
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env PREDICTIONS_A=<path> --env PREDICTIONS_B=<path> --env COMPARISON=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
