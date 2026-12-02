# parma_light-catalog

Ready-to-run nodes and workflows for [PARMA-light](https://github.com/fraunhofer-iais/parma_light):
containerised ML and assessment steps with file-based interfaces. The images are built
reproducibly with [reproflow](https://github.com/fraunhofer-iais/reproflow); running them needs
only Docker, or PARMA-light. The nodes span four practical
assessment scenarios and a range of frameworks (scikit-learn, XGBoost, ONNX Runtime, PyTorch,
Transformers, sentence-transformers, Ray, MLflow, Fairlearn, SHAP), and serve as further examples
for both reproflow and PARMA-light.

Contents: [Nodes](#nodes) · [Scenarios and workflows](#scenarios-and-workflows) ·
[Interfaces](#interfaces) · [Run a node](#run-a-node) · [Build the images](#build-the-images) ·
[Run a workflow in PARMA-light](#run-a-workflow-in-parma-light) · [Tested with](#tested-with) ·
[Third-party models and datasets](#third-party-models-and-datasets)

## Nodes

20 nodes. All run on the CPU; text-classifier-train uses a GPU when one is visible. Pinned models,
datasets and weights are built into the images.

| node | does | frameworks, pinned artifacts | scenarios |
|---|---|---|---|
| [tabular-data-validation](nodes/tabular-data-validation) | schema, range, missing-value and drift (PSI) checks | pandas | 3, 4 |
| [xgboost-train](nodes/xgboost-train) | gradient-boosted trees | XGBoost | 3 |
| [xgboost-predict](nodes/xgboost-predict) | batch inference | XGBoost | 3, 4 |
| [onnx-predict](nodes/onnx-predict) | batch inference of any ONNX classifier | ONNX Runtime | 1 |
| [classification-metrics](nodes/classification-metrics) | metrics with bootstrap intervals and limits | scikit-learn | 1–4 |
| [calibration-assessment](nodes/calibration-assessment) | ECE, MCE, Brier, reliability diagram | NumPy, Matplotlib | 1, 3 |
| [fairness-assessment](nodes/fairness-assessment) | demographic parity, equalized odds per attribute | Fairlearn | 1 |
| [shap-explanations](nodes/shap-explanations) | global SHAP attributions, watched features | SHAP, XGBoost | 3, 1 |
| [model-comparison](nodes/model-comparison) | McNemar test, paired bootstrap | SciPy | 2, 3 |
| [seed-variability](nodes/seed-variability) | mean, std, interval, coefficient of variation over seeds | SciPy | 2, 3 |
| [assessment-report](nodes/assessment-report) | HTML report and overall verdict | Jinja2 | 1, 3 |
| [site-statistics](nodes/site-statistics) | aggregates with small-cell suppression | pandas | 4 |
| [image-corruptions](nodes/image-corruptions) | noise, blur, brightness, contrast, JPEG at severities 1–5 | Pillow | 1, 2 |
| [torchvision-classifier-predict](nodes/torchvision-classifier-predict) | ImageNet classification | PyTorch, torchvision; ResNet-18 weights (URL + sha256) | 1, 2 |
| [hf-dataset-snapshot](nodes/hf-dataset-snapshot) | seeded evaluation set with manifest | pandas; `stanfordnlp/imdb` (HF dataset) | 2 |
| [hf-text-classifier-predict](nodes/hf-text-classifier-predict) | text classification | Transformers; `distilbert-base-uncased-finetuned-sst-2-english` | 2 |
| [rag-retrieval-eval](nodes/rag-retrieval-eval) | recall@k, MRR, nDCG@10 | sentence-transformers; `all-MiniLM-L6-v2` | 2 |
| [llm-mc-benchmark](nodes/llm-mc-benchmark) | multiple-choice log-likelihood scoring | Transformers; `EleutherAI/pythia-70m-deduped`, `allenai/ai2_arc` | 2 |
| [text-classifier-train](nodes/text-classifier-train) | fine-tuning with data-parallel workers, a learning-rate sweep, experiment tracking | PyTorch (CUDA 12.6), Transformers, Ray (Data, Train, Tune), MLflow; `google/bert_uncased_L-2_H-128_A-2` | 3 |
| [text-classifier-predict](nodes/text-classifier-predict) | text classification with a model from a channel | Transformers | 3 |

## Scenarios and workflows

| scenario | what the workflows do | file |
|---|---|---|
| **1. Third-party assessment**: a testing body assesses a model it didn't build | a credit model (ONNX) through metrics, calibration, fairness and explanations into a report; vision robustness under seeded image corruptions | [1_third_party_assessment.parma](workflows/1_third_party_assessment.parma) |
| **2. Model selection**: candidates compared on the same data and metrics | two text classifiers, two embedding models and two small LLMs, each pair compared on a pinned evaluation set | [2_model_selection.parma](workflows/2_model_selection.parma) |
| **3. Release gate**: every new model version passes the same checks | data validation, retraining, metrics, calibration, comparison with production and a report whose verdict is the release decision; seed stability over five seeds; the same gate for a text model retrained with Ray Train, Ray Tune and MLflow | [3_release_gate.parma](workflows/3_release_gate.parma) |
| **4. Compute-to-data**: the data may not leave its site | validation, prediction, metrics and small-cell-suppressed statistics next to the data; only aggregates leave | [4_compute_to_data.parma](workflows/4_compute_to_data.parma) |

The "candidate B" nodes of scenario 2 (`*_b`, image version 2) are the same node with another
pinned model: tiny-bert-sst2-distilled, paraphrase-MiniLM-L3-v2 and pythia-160m-deduped. To build
one, change the `repo` of the node's model artifact in a copy, then `rfpy lock`,
`reproflow onboard` and `reproflow export parma --image-version 2`.

## Interfaces

- **Channels.** Every input and output is a file or directory at a fixed path
  in the container (`/data/in/…`, `/data/out/…`); PARMA-light mounts it there.
  The path is also the default of an env var (`PREDICTIONS`, `METRICS`, …), so
  the same node runs locally with other paths. Parameters are env vars with
  defaults in the code; seeds are `RF_SEED`.
- **Predictions schema** (Parquet): `id`, `pred`, `label`, and `score`
  (positive-class probability) or `proba_<k>` columns. Every inference node
  writes it; every assessment node reads it. That is why one fairness,
  calibration or comparison procedure serves every model.
- **Report envelope** (`parma-catalog/report/v1`, JSON): `node`, `version`,
  `inputs` (sha256 of each), `results`, `checks` (name, passed, value, limit)
  and `passed`. assessment-report, seed-variability and a workflow's decision
  logic read reports without knowing which node wrote them.
- **Pinned artifacts** (models, datasets, weights) are part of the image,
  pinned by commit and sha256 of every file, and are no channel at all: a node
  that evaluates "model X" can't be handed another model by accident.

## Run a node

A node is a plain container image: mount its inputs and outputs at the paths in its README, and
set its parameters as environment variables.

```bash
mkdir -p out && chmod 777 out
docker run --rm -v $PWD/testdata/credit/predictions_a.parquet:/data/in/predictions.parquet:ro \
    -v $PWD/out:/data/out -e 'THRESHOLDS={"accuracy": 0.65}' classification_metrics:1
#   accuracy=0.6883, balanced_accuracy=0.6869, macro_f1=0.6870, roc_auc=0.7576, average_precision=0.7749
```

reproflow is not needed for that. The images aren't published in a registry yet, so build them
once (next section), or load images someone built for you (`docker save` / `docker load`).

## Build the images

The nodes are reproflow projects, each with its own lock and flake, so every image is built from
pinned dependencies and models. Building needs
[reproflow](https://github.com/fraunhofer-iais/reproflow) 0.0.1 with its Python plugin rf-py
([getting started](https://fraunhofer-iais.github.io/reproflow/getting-started/)), Nix and Docker:

```bash
cd nodes/classification-metrics
reproflow onboard && reproflow export parma        # the image (classification_metrics:1) and its PARMA-light declaration
reproflow run .#run --env PREDICTIONS=../../testdata/credit/predictions_a.parquet \
    --env METRICS=/tmp/metrics.json            # or run it without a container, recorded and replayable
```

The nodes bind their files and parameters to environment variables, which rf-py reads as an open
[node interface](https://fraunhofer-iais.github.io/reproflow/node_interface/); `export parma` makes
the parameters value channels and the files mounts. [parma/nodes.parma](parma/nodes.parma) holds
the declarations of all nodes (`python3 scripts/parma_node_defs.py` writes them from the compiled
specs, without building images). [testdata](testdata) holds small synthetic data for every node,
generated by `testdata/make_testdata.py`.

## Run a workflow in PARMA-light

The workflow files are PARMA-light command files (`data`, `node`, `workflow`, `run` blocks) for
PARMA-light v2.1.

1. Have the node images in Docker ([build them](#build-the-images); the declarations reference `name:1`).
2. Set `store.base_dir` in PARMA-light's `parma_light.yaml` to this repository (the data
   definitions use paths relative to it), and start the server (`./admin.sh server`).
3. Upload the declarations and a workflow file.
   [scripts/parma_upload.py](scripts/parma_upload.py) uploads nodes, data, workflows and runs in
   that order, since PARMA-light's upload routes take one kind of definition each:

```bash
export PARMA_URL=http://localhost:8080 PARMA_USER=... PARMA_PASSWORD=...
python3 scripts/parma_upload.py parma/nodes.parma workflows/4_compute_to_data.parma
```

The runs show up in PARMA-light's web frontend with their inputs, outputs and logs.

PARMA-light v2.1 neither copies nor hashes directories: the image folder of scenario 1 and the
directories passed between nodes (corrupted images, the retrained model, the MLflow store) are
`storage: "extern"`, under `temp/parma_light-catalog/` relative to the server's working directory.
With Docker's user-namespace remapping, create these directories beforehand and make them writable
for all (`chmod 777`).

## Tested with

reproflow 0.0.1 and PARMA-light v2.1, on Linux with Docker:

- every node builds with `reproflow onboard`, and `reproflow export parma` gives exactly the
  declarations in [parma/nodes.parma](parma/nodes.parma) and, for the candidate-B images, in
  workflow 2;
- all nine workflows run end to end in PARMA-light;
- for orientation, on the test data: DistilBERT-SST-2 0.879 accuracy on the IMDB sample (candidate
  B 0.765), Pythia-70m 0.44 on ARC-Easy (Pythia-160m 0.38, chance 0.25). The test images are
  synthetic shapes, so the vision workflow checks the wiring, not the model.

## Third-party models and datasets

The nodes pin these at build time; they are not part of this repository. Licenses as stated by
their providers (check before reuse):

| model or dataset | used by | license |
|---|---|---|
| [distilbert-base-uncased-finetuned-sst-2-english](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) | hf-text-classifier-predict | Apache-2.0 |
| [tiny-bert-sst2-distilled](https://huggingface.co/philschmid/tiny-bert-sst2-distilled) | hf-text-classifier-predict (candidate B) | Apache-2.0 |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | rag-retrieval-eval | Apache-2.0 |
| [paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) | rag-retrieval-eval (candidate B) | Apache-2.0 |
| [pythia-70m-deduped](https://huggingface.co/EleutherAI/pythia-70m-deduped), [pythia-160m-deduped](https://huggingface.co/EleutherAI/pythia-160m-deduped) | llm-mc-benchmark (A, B) | Apache-2.0 |
| [bert_uncased_L-2_H-128_A-2](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) | text-classifier-train | Apache-2.0 |
| [ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc) | llm-mc-benchmark | CC BY-SA 4.0 |
| [imdb](https://huggingface.co/datasets/stanfordnlp/imdb) | hf-dataset-snapshot | as published by its authors (Maas et al., 2011) |
| [ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) | torchvision-classifier-predict | torchvision (BSD-3-Clause); trained on ImageNet |

## Layout

```
nodes/<name>/       one reproflow project per node: pyproject.toml, uv.lock, src/, README.md,
                    reproflow.spec.json, flake.nix, flake.lock (and reproflow.lock.json for pinned artifacts)
parma/nodes.parma   PARMA-light node declarations of all nodes
workflows/          the four scenarios as PARMA-light command files
testdata/           synthetic test data and its generator
scripts/            parma_upload.py (load into PARMA-light), parma_node_defs.py (declarations
                    from the specs), validate.py (PARMA-light schema and references)
```

## Status and maintenance

parma_light-catalog accompanies [reproflow](https://github.com/fraunhofer-iais/reproflow) and
[PARMA-light](https://github.com/fraunhofer-iais/parma_light). It is maintained on a best-effort
basis, without a release schedule. Issues and pull requests are welcome.

## Acknowledgement

parma_light-catalog was developed at [Fraunhofer IAIS](https://www.iais.fraunhofer.de).

This work was supported by the Ministry of Economic Affairs, Industry, Climate Action and Energy of
the State of North Rhine-Westphalia as part of the flagship project
[ZERTIFIZIERTE KI](https://www.zertifizierte-ki.de).

## License

[Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)); security issues: [SECURITY.md](SECURITY.md);
[code of conduct](CODE_OF_CONDUCT.md). If you use it in research, please cite it
([CITATION.cff](CITATION.cff)).
