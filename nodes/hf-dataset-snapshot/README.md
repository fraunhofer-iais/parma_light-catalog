# hf-dataset-snapshot

A fixed evaluation set cut from a pinned Hugging Face dataset: a seeded sample of one split as Parquet (id, text, label), with a manifest of the exact source files.

**Scenarios:** [Model selection campaign](../../README.md#scenario-2)

Model selection campaign (scenario 2): every candidate is evaluated on exactly the
same examples, and the campaign can say which dataset revision and which rows those
were. The dataset is pinned by reproflow (commit + sha256 of every file) and built
into the image, so the node needs no network.

Which dataset: the artifact `dataset` in pyproject.toml (`rfpy artifact update`).
SPLIT_GLOB picks its files, TEXT_COLUMN / LABEL_COLUMN its columns, SAMPLE the size.

## Inputs

_(none: everything it needs is pinned in the image)_

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `eval_set` | `EVAL_SET` | `/data/out/eval.parquet` | id, text, label |
| `manifest` | `MANIFEST` | `/data/out/manifest.json` | source files with sha256, sampling, label counts |

## Parameters (env vars)

- `SPLIT_GLOB`: files of the split (**/test-*.parquet)
- `TEXT_COLUMN`: text column (text)
- `LABEL_COLUMN`: label column (label)
- `SAMPLE`: rows, 0 = all (1000)
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env EVAL_SET=<path> --env MANIFEST=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
