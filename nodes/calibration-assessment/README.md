# calibration-assessment

Calibration of predicted probabilities: expected/maximum calibration error, Brier score and a reliability diagram.

**Scenarios:** [Third-party assessment](../../README.md#scenario-1), [Release gate](../../README.md#scenario-3)

Third-party assessment (scenario 1): a credit or triage model whose scores are read
as probabilities must be calibrated, not only accurate. Release gate (scenario 3):
calibration error must stay below a limit for every new version.

Binary predictions (score column): calibration of the positive-class probability.
Multi-class (proba_<k> columns): top-label calibration (confidence of the predicted
class vs. its accuracy).

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions` | `PREDICTIONS` | `/data/in/predictions.parquet` | predictions schema with score or proba_<k> |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `calibration` | `CALIBRATION` | `/data/out/calibration.json` | ECE, MCE, Brier, bins, check |
| `reliability_plot` | `RELIABILITY_PLOT` | `/data/out/reliability.png` | reliability diagram |

## Parameters (env vars)

- `BINS`: number of equal-width bins (15)
- `ECE_MAX`: largest acceptable expected calibration error (0.05)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env PREDICTIONS=<path> --env CALIBRATION=<path> --env RELIABILITY_PLOT=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
