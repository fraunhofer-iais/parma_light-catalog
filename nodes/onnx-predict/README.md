# onnx-predict

Batch inference with any ONNX classifier: a model file and a table in, predictions out.

**Scenarios:** [Third-party assessment](../../README.md#scenario-1)

Third-party assessment (scenario 1): a customer delivers the model as an ONNX file
(exported from scikit-learn, PyTorch, TensorFlow, ...) instead of a container. The
testing body runs it in this fixed, framework-neutral runtime, offline.

Features: FEATURES (comma-separated), else every column except ID_COLUMN and
LABEL_COLUMN, in table order, as float32. Outputs are recognised by shape: a 1-d
integer output is the predicted class, a 2-d float output the class probabilities.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `model` | `MODEL` | `/data/in/model.onnx` | the customer's model as ONNX |
| `data` | `DATA` | `/data/in/data.parquet` | evaluation table |

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `predictions` | `PREDICTIONS` | `/data/out/predictions.parquet` | predictions schema: id, pred, score or proba_<k>, label |

## Parameters (env vars)

- `FEATURES`: comma-separated feature columns (default: all but id and label)
- `ID_COLUMN`: id column (id)
- `LABEL_COLUMN`: label column (label)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env MODEL=<path> --env DATA=<path> --env PREDICTIONS=<path>
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```
