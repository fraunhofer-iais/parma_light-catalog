# seed-variability

Seed variability of a result: mean, standard deviation and confidence interval of metrics over repeated runs that differ only in their seed.

**Scenarios:** [Model selection campaign](../../README.md#scenario-2), [Release gate](../../README.md#scenario-3)

Model selection campaign (scenario 2): a candidate is only "better" if the gap exceeds
its run-to-run spread. Release gate (scenario 3): the training must be seed-stable
before its result is trusted. The repeated runs themselves are orchestration (a
fan-out over seeds); this node evaluates them.

Input: a directory with one report per run (this repository's report envelope, e.g.
from classification-metrics), metrics read from results.metrics. METRICS selects
which (default: all); CV_MAX is the largest acceptable coefficient of variation.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `runs` | `RUNS` | `/data/in/runs` | one report per run (results.metrics) |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `variability` | `VARIABILITY` | `/data/out/variability.json` | per metric: values, mean, std, interval, cv, check |

## Parameters (env vars)

- `METRICS`: metrics to evaluate (default: all shared)
- `CV_MAX`: largest acceptable coefficient of variation (0.02)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env RUNS=<path> --env VARIABILITY=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
