# assessment-report

Assessment report: all reports of a workflow combined into one HTML document plus a machine-readable summary with the overall verdict.

**Scenarios:** [Third-party assessment](../../README.md#scenario-1), [Release gate](../../README.md#scenario-3)

Third-party assessment (scenario 1): the document the testing body hands over, with
the hash of every input it is based on. Release gate (scenario 3): summary.passed is
the release decision a workflow (or a human) acts on.

Input: a directory of reports in this repository's envelope (parma-catalog/report/v1).
REQUIRED: comma-separated node names that must be present (a missing procedure fails
the assessment instead of silently passing it).

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `results` | `RESULTS` | `/data/in/results` | reports in the parma-catalog/report/v1 envelope |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `report_html` | `REPORT_HTML` | `/data/out/report.html` | the assessment document |
| `summary` | `SUMMARY` | `/data/out/summary.json` | procedures, failed checks; passed = overall verdict |

## Parameters (env vars)

- `TITLE`: document title
- `REQUIRED`: comma-separated nodes whose report must be present

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env RESULTS=<path> --env REPORT_HTML=<path> --env SUMMARY=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
