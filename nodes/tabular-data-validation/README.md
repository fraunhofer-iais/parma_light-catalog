# tabular-data-validation

Validate a new tabular data batch against a column schema and a reference batch.

**Scenarios:** [Release gate](../../README.md#scenario-3), [Compute-to-data](../../README.md#scenario-4)

Release gate (scenario 3): a new training batch must pass before retraining starts.
Compute-to-data (scenario 4): a site checks its local data before any model touches it.

Checks per column: present, missing fraction, value range (numbers), known values
(categories), and drift against the reference as population stability index (PSI).
The report's `passed` is the gate decision; the node itself always exits 0 when it
could check, so the workflow (not a crash) decides what happens next.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `data` | `DATA` | `/data/in/data.parquet` | the new batch |
| `reference` | `REFERENCE` | `/data/in/reference.parquet` | the batch the model was trained on |
| `schema` | `SCHEMA` | `/data/in/schema.json` | columns: type (number, category, id), min, max, values, nullable |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `report` | `REPORT` | `/data/out/report.json` | checks per column; passed = the gate decision |

## Parameters (env vars)

- `MAX_MISSING_FRACTION`: largest missing fraction of a non-nullable column (0.05)
- `DRIFT_PSI_MAX`: largest population stability index against the reference (0.2)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env DATA=<path> --env REFERENCE=<path> --env SCHEMA=<path> --env REPORT=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
