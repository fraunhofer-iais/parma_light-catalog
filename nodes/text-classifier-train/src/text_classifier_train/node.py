"""Fine-tune a pinned transformer for text classification, as an MLOps pipeline does it:
Ray Data prepares the batches, Ray Train runs data-parallel workers, Ray Tune sweeps the
learning rate, MLflow tracks every trial.

Release gate (scenario 3), for a text model: the retraining step whose model only ships
after the assessment nodes downstream have passed (text-classifier-predict, then
classification-metrics, calibration-assessment, model-comparison, assessment-report).
The step parallelises inside its container; PARMA-light sees one step. Its MLflow store
is an output channel: every trial's parameters and metrics, archived and hashed with the run.

Input: Parquet with id, text, label (integers 0..k-1). A seeded split keeps VALID_FRACTION
for validation; the best trial (validation accuracy) is the model written out, with its
tokenizer, as a Hugging Face model directory. Runs on a GPU if one is visible, else on the CPU.

Reproducibility: the node's profile is applied in the driver and, through Ray's runtime-env
hook, in every Ray worker (reproflow_runtime, a project-owned copy of rf-py-sdk's runtime).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from .reproflow_runtime import apply_profile

NODE, VERSION = "text-classifier-train", "0.1.0"


def env_path(var: str, default: str) -> Path:
    """Where a channel is: the env var if set (local runs), else the fixed container path (PARMA mounts it there)."""
    return Path(os.environ.get(var, default))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            h.update(f.relative_to(path).as_posix().encode() + b"\0" + bytes.fromhex(sha256(f)))
        return h.hexdigest()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(name: str, passed, value=None, limit=None) -> dict:
    return {"name": name, "passed": bool(passed), "value": value, "limit": limit}


def write_report(path: Path, inputs: dict, results: dict, checks: list) -> None:
    """The envelope every report of this repository has (parma-catalog/report/v1)."""
    report = {"schema": "parma-catalog/report/v1", "node": NODE, "version": VERSION,
              "inputs": {k: "sha256:" + sha256(p) for k, p in inputs.items()},
              "results": results, "checks": checks, "passed": all(c["passed"] for c in checks)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def train_loop(config: dict) -> None:
    """One Ray Train worker: its shard of the training data, the whole validation set."""
    import torch
    from ray import train
    from transformers import AutoModelForSequenceClassification

    dev = train.torch.get_device()
    model = AutoModelForSequenceClassification.from_pretrained(config["model_dir"], num_labels=config["num_labels"])
    model = train.torch.prepare_model(model)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    shard, valid = train.get_dataset_shard("train"), train.get_dataset_shard("valid")

    def batches(ds, shuffle):
        return ds.iter_torch_batches(batch_size=config["batch_size"], local_shuffle_buffer_size=256 if shuffle else None,
                                     local_shuffle_seed=config["seed"] if shuffle else None, device=dev)

    for epoch in range(config["epochs"]):
        model.train()
        for b in batches(shard, shuffle=True):
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["label"])
            opt.zero_grad()
            out.loss.backward()
            opt.step()
        model.eval()
        correct = total = 0
        loss_sum = 0.0
        with torch.no_grad():
            for b in batches(valid, shuffle=False):
                out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["label"])
                loss_sum += float(out.loss) * len(b["label"])
                correct += int((out.logits.argmax(-1) == b["label"]).sum())
                total += len(b["label"])
        metrics = {"epoch": epoch + 1, "val_loss": loss_sum / total, "val_accuracy": correct / total}
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = None
            if train.get_context().get_world_rank() == 0:
                inner = model.module if hasattr(model, "module") else model
                torch.save({k: v.detach().cpu() for k, v in inner.state_dict().items()}, Path(tmp) / "model.pt")
                checkpoint = train.Checkpoint.from_directory(tmp)
            train.report(metrics, checkpoint=checkpoint)


def main() -> None:
    profile = apply_profile()  # before Ray starts: workers inherit the env and get the in-process part
    seed = profile["seed"]["value"] or 0
    import numpy as np
    import ray
    import ray.data
    import torch
    from ray import train, tune
    from ray.air.integrations.mlflow import MLflowLoggerCallback
    from ray.train.torch import TorchTrainer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    train_path = env_path("TRAIN", "/data/in/train.parquet")
    model_out = env_path("MODEL", "/data/out/model")
    summary_out = env_path("SUMMARY", "/data/out/training_summary.json")
    base = Path(os.environ["HF_MODEL_DIR"])  # the pinned base model (set by the node's wrapper)
    workers = int(os.environ.get("NUM_WORKERS", "2"))
    samples = int(os.environ.get("TUNE_SAMPLES", "4"))
    epochs = int(os.environ.get("EPOCHS", "2"))
    max_length = int(os.environ.get("MAX_LENGTH", "64"))
    min_accuracy = float(os.environ.get("MIN_ACCURACY", "0.7"))
    valid_fraction = float(os.environ.get("VALID_FRACTION", "0.2"))
    gpu = torch.cuda.is_available()

    df = pd.read_parquet(train_path)
    labels = sorted(int(x) for x in df["label"].unique())
    valid_df = df.sample(frac=valid_fraction, random_state=seed).sort_values("id")
    train_df = df.drop(valid_df.index).sort_values("id")
    tokenizer = AutoTokenizer.from_pretrained(base)

    def tokenize(batch: pd.DataFrame) -> pd.DataFrame:
        enc = tokenizer(list(batch["text"]), truncation=True, padding="max_length", max_length=max_length)
        return pd.DataFrame({"input_ids": list(np.array(enc["input_ids"])),
                             "attention_mask": list(np.array(enc["attention_mask"])),
                             "label": batch["label"].astype("int64").to_numpy()})

    cpus = max(2, min(os.cpu_count() or 2, workers * 2))
    ray.init(num_cpus=cpus, num_gpus=1 if gpu else 0, include_dashboard=False, log_to_driver=False)
    store = Path(tempfile.mkdtemp(prefix="ray-results-"))
    try:
        base_config = {"model_dir": str(base), "num_labels": len(labels), "epochs": epochs, "batch_size": 32, "seed": seed}

        def trial(config, train_df, valid_df):
            """One Tune trial: a Ray Train run (Ray Train v2 runs inside a Tune function)."""
            from ray.tune.integration.ray_train import TuneReportCallback
            datasets = {name: ray.data.from_pandas(part[["text", "label"]]).map_batches(tokenize, batch_format="pandas")
                        for name, part in (("train", train_df), ("valid", valid_df))}
            TorchTrainer(
                train_loop,
                train_loop_config={**base_config, "lr": config["lr"]},
                scaling_config=train.ScalingConfig(num_workers=1 if gpu else workers, use_gpu=gpu),
                datasets=datasets,
                dataset_config=train.DataConfig(datasets_to_split=["train"]),
                run_config=train.RunConfig(storage_path=str(store), name=f"train-{tune.get_context().get_trial_id()}",
                                           callbacks=[TuneReportCallback()]),
            ).fit()

        callbacks = []
        if os.environ.get("MLFLOW_TRACKING_URI"):  # the store reproflow_runtime set up from RF_MLFLOW_DIR
            callbacks.append(MLflowLoggerCallback(tracking_uri=os.environ["MLFLOW_TRACKING_URI"],
                                                  experiment_name=NODE, save_artifact=False))
        tuner = tune.Tuner(
            tune.with_resources(tune.with_parameters(trial, train_df=train_df, valid_df=valid_df), {"cpu": 0.01}),
            param_space={"lr": tune.loguniform(1e-4, 3e-3)},
            tune_config=tune.TuneConfig(num_samples=samples, metric="val_accuracy", mode="max",
                                        max_concurrent_trials=1 if gpu else max(1, cpus // workers)),
            run_config=tune.RunConfig(storage_path=str(store), name="tune", callbacks=callbacks),
        )
        grid = tuner.fit()
        trials = sorted(({"lr": r.config["lr"], "val_accuracy": r.metrics["val_accuracy"],
                          "val_loss": r.metrics["val_loss"], "path": r.metrics.get("checkpoint_path")}
                         for r in grid if r.metrics and "val_accuracy" in r.metrics), key=lambda t: t["lr"])
        best = max(trials, key=lambda t: (t["val_accuracy"], -t["val_loss"]))
        model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(labels))
        model.load_state_dict(torch.load(Path(best["path"]) / "model.pt"))
        if model_out.exists():   # empty it, but keep the directory: in a container it is a mount point
            for child in model_out.iterdir():
                shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
        model.save_pretrained(model_out)
        tokenizer.save_pretrained(model_out)
    finally:
        ray.shutdown()
        shutil.rmtree(store, ignore_errors=True)

    for t in trials:
        t.pop("path")
    write_report(summary_out, {"train": train_path, "base_model": base},
                 {"trials": trials, "best": {k: best[k] for k in ("lr", "val_accuracy", "val_loss")},
                  "train_rows": len(train_df), "valid_rows": len(valid_df), "labels": labels,
                  "device": "cuda" if gpu else "cpu", "workers": 1 if gpu else workers, "epochs": epochs,
                  "mlflow": bool(callbacks)},
                 [check("val_accuracy", best["val_accuracy"] >= min_accuracy, best["val_accuracy"], min_accuracy)])
    print(json.dumps({"best": best, "trials": len(trials)}, default=str))
