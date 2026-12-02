# site-statistics

Aggregate statistics of a local dataset that are safe to release: counts, means, quantiles and histograms, with every cell below a minimum size suppressed.

**Scenarios:** [Compute-to-data](../../README.md#scenario-4)

Compute-to-data (scenario 4): the container goes to the site (a hospital, a plant),
runs next to data that may not leave it, and only this aggregate comes back. Several
sites' outputs can be compared or pooled without anyone seeing a single record.

K_MIN: smallest group or histogram cell that may be released (default 10); smaller
ones are reported as suppressed, never as numbers. GROUP_BY: optional column for
per-group counts and means.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `data` | `DATA` | `/data/in/data.parquet` | the site's local table; never leaves the site |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `statistics` | `STATISTICS` | `/data/out/statistics.json` | counts, means, quantiles, histograms; suppressed cells as null |

## Parameters (env vars)

- `K_MIN`: smallest releasable cell (10)
- `COLUMNS`: numeric columns (default: all)
- `GROUP_BY`: optional grouping column
- `BINS`: histogram bins (10)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env DATA=<path> --env STATISTICS=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
