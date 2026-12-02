# image-corruptions

Corrupted copies of an image set (noise, blur, brightness, contrast, JPEG) at a given severity, for robustness testing.

**Scenarios:** [Third-party assessment](../../README.md#scenario-1), [Model selection campaign](../../README.md#scenario-2)

Third-party assessment (scenario 1) and model selection (scenario 2): the same
corruptions at the same severities for every model under test, from a pinned,
seeded procedure. One run produces one severity; a workflow fans out over
severities and feeds each corrupted set to the model's inference node.

Input: a directory of images plus labels.parquet (file, label). Output: the same
layout with corrupted images, so any inference node reads it like the original.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `images` | `IMAGES` | `/data/in/images` | images plus labels.parquet (file, label) |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `corrupted` | `CORRUPTED` | `/data/out/corrupted` | the same layout, corrupted, plus corruption.json |

## Parameters (env vars)

- `CORRUPTION`: gaussian_noise, gaussian_blur, brightness, contrast or jpeg (gaussian_noise)
- `SEVERITY`: 1..5 (3)
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env IMAGES=<path> --env CORRUPTED=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
