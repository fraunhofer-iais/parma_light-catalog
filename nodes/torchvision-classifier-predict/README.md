# torchvision-classifier-predict

Image classification with a pretrained torchvision ResNet-18 (ImageNet weights, pinned by URL and sha256): an image directory in, predictions out.

**Scenarios:** [Third-party assessment](../../README.md#scenario-1), [Model selection campaign](../../README.md#scenario-2)

Third-party assessment (scenario 1): stands for the customer's vision model in a
robustness assessment; it reads the clean set and every corrupted set produced by
image-corruptions, and classification-metrics turns each into accuracy per severity.
Model selection (scenario 2): one candidate architecture among several.

Input: a directory of images plus optional labels.parquet (file, label as ImageNet
class index). Output: predictions schema (id = file name, pred, score = top-1
probability, label) plus the top-5 classes.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `images` | `IMAGES` | `/data/in/images` | images plus optional labels.parquet (file, label) |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions` | `PREDICTIONS` | `/data/out/predictions.parquet` | predictions schema plus top5 |

## Parameters (env vars)

- `BATCH_SIZE`: images per batch (16)
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env IMAGES=<path> --env PREDICTIONS=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
