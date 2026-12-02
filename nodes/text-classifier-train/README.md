# text-classifier-train

Fine-tune a pinned transformer for text classification, the way an MLOps pipeline does it:
Ray Data prepares the batches, Ray Train runs data-parallel workers, Ray Tune sweeps the
learning rate, MLflow tracks every trial. The pipeline follows the training part of
[Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) (a well-known MLOps course), with a small base model
so that it also runs on a CPU.

**Scenarios:** [Release gate](../../README.md#scenario-3)

Release gate (scenario 3), for a text model: the retraining step whose model only ships
after the assessment nodes downstream have passed
([text-classifier-predict](../text-classifier-predict), then classification-metrics,
calibration-assessment, model-comparison, assessment-report). The step parallelises inside
its container; PARMA-light sees one step. Its MLflow store is an output channel: the
parameters and metrics of every trial, archived and hashed with the run.

A seeded split keeps `VALID_FRACTION` of the training table for validation; the best trial
(validation accuracy) is written out with its tokenizer as a Hugging Face model directory.
Runs on a GPU if one is visible (PyTorch CUDA 12.6 builds, V100 and newer), else on the CPU.

**Reproducibility:** profile `serial`. The profile is applied in the driver and, through Ray's
runtime-env hook, in every Ray worker (`reproflow_runtime.py`, a project-owned copy of
rf-py-sdk's runtime): seeds, deterministic kernels, single-threaded math, Ray Data in
order, `PYTHONHASHSEED`. Two runs with the same inputs and seed give the same model, bit for
bit, on the same hardware (verified on CPU and on a V100). The MLflow store never compares
bitwise (run ids are random, runs carry timestamps); its fingerprint is `none`.

## Inputs

| channel | env var | container path | content |
|---|---|---|---|
| `train` | `TRAIN` | `/data/in/train.parquet` | training table: id, text, label (0..k-1) |

Pinned in the image: `google/bert_uncased_L-2_H-128_A-2` (Hugging Face, 2 layers, 4.4M parameters).

## Outputs

| channel | env var | container path | content |
|---|---|---|---|
| `model` | `MODEL` | `/data/out/model` | the best trial's model and tokenizer (`save_pretrained`) |
| `training_summary` | `SUMMARY` | `/data/out/training_summary.json` | report envelope: every trial (lr, validation accuracy and loss), the best, check `val_accuracy >= MIN_ACCURACY` |
| `mlflow` | `RF_MLFLOW_DIR` | `/data/out/mlflow` | the MLflow store (sqlite database): one run per trial, tagged with the reproflow profile |

## Parameters (env vars)

- `NUM_WORKERS`: Ray Train workers on the CPU (2; one worker on a GPU)
- `TUNE_SAMPLES`: learning rates tried, sampled log-uniformly from 1e-4..3e-3 (4)
- `EPOCHS`: epochs per trial (2)
- `MAX_LENGTH`: tokens per text (64)
- `MIN_ACCURACY`: the check on the best validation accuracy (0.7)
- `VALID_FRACTION`: validation share of the training table (0.2)
- `RF_SEED`: seed (0)

## Run

```bash
reproflow check && reproflow compile
reproflow run .#run --env TRAIN=../../testdata/reviews/train.parquet --env MODEL=/tmp/model \
    --env SUMMARY=/tmp/training_summary.json --env RF_MLFLOW_DIR=/tmp/mlflow [--env CUDA_VISIBLE_DEVICES=0]
reproflow ship && reproflow export parma     # the PARMA-light node declaration
```

The image is large (about 6 GB: PyTorch with the CUDA libraries, Ray, MLflow).
