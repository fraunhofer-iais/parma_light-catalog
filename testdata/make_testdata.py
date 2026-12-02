"""Synthetic test data for the nodes and workflows of this repository (seeded, no real
people or organisations):

  credit/        a credit-default table: train, a drifted new batch, test, the sensitive
                 attributes of the test rows (separate file), a column schema, a
                 customer model as ONNX, a centrally trained XGBoost model (for the
                 compute-to-data site), and predictions of two models on the test set
  runs/          classification-metrics-style reports of five seeds (seed-variability)
  images/        small PNG images with labels.parquet (image-corruptions, torchvision)
  search/        a document corpus and judged queries (rag-retrieval-eval)
  reviews/       templated product reviews with sentiment labels (a little label noise):
                 train, eval, and a "production model's" predictions on eval
                 (text-classifier-train/-predict, the text release gate)

    uv run --no-project --python 3.12 --with numpy,pandas,pyarrow,scikit-learn,skl2onnx,onnx,pillow,xgboost-cpu python testdata/make_testdata.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
FEATURES = ["income", "debt_ratio", "age", "years_employed", "credit_lines", "late_payments"]


def credit_table(rng: np.random.Generator, n: int, start: int, income_shift: float = 0.0) -> pd.DataFrame:
    group = rng.choice(["a", "b"], size=n, p=[0.6, 0.4])  # a synthetic sensitive attribute
    income = rng.lognormal(10.6 + income_shift - 0.15 * (group == "b"), 0.45, n).round(0)
    age = rng.integers(21, 71, n)
    df = pd.DataFrame({
        "id": [f"c{start + i:06d}" for i in range(n)],
        "income": income,
        "debt_ratio": rng.beta(2, 5, n).round(4),
        "age": age,
        "years_employed": np.minimum(age - 18, rng.gamma(2.0, 3.0, n)).round(1),
        "credit_lines": rng.poisson(3, n),
        "late_payments": rng.poisson(0.6, n),
    })
    logit = (-1.2 - 1.6 * (np.log(df.income) - 10.6) + 3.5 * df.debt_ratio + 0.55 * df.late_payments
             - 0.04 * df.years_employed - 0.01 * (df.age - 45))
    df["label"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["_group"] = group
    df["_age_band"] = pd.cut(df.age, [0, 34, 54, 200], labels=["<35", "35-54", ">=55"]).astype(str)
    return df


def predictions(model, test: pd.DataFrame) -> pd.DataFrame:
    score = model.predict_proba(test[FEATURES].to_numpy(float))[:, 1]
    return pd.DataFrame({"id": test.id, "pred": (score >= 0.5).astype(int), "score": score, "label": test.label})


def report(node: str, metrics: dict) -> dict:
    return {"schema": "parma-catalog/report/v1", "node": node, "version": "0.1.0", "inputs": {},
            "results": {"metrics": metrics}, "checks": [], "passed": True}


def main() -> None:
    rng = np.random.default_rng(20261107)
    credit = HERE / "credit"
    credit.mkdir(exist_ok=True)
    train, batch, test = credit_table(rng, 1500, 0), credit_table(rng, 500, 100000, 0.35), credit_table(rng, 600, 200000)
    public = ["id", *FEATURES, "label"]
    train[public].to_parquet(credit / "train.parquet", index=False)
    batch[public].to_parquet(credit / "batch_drifted.parquet", index=False)
    test[public].to_parquet(credit / "test.parquet", index=False)
    test[["id"]].assign(group=test._group, age_band=test._age_band).to_parquet(credit / "sensitive.parquet", index=False)
    schema = {"columns": {"id": {"type": "id"}, "income": {"type": "number", "min": 0},
                          "debt_ratio": {"type": "number", "min": 0, "max": 1}, "age": {"type": "number", "min": 18, "max": 100},
                          "years_employed": {"type": "number", "min": 0}, "credit_lines": {"type": "number", "min": 0},
                          "late_payments": {"type": "number", "min": 0}, "label": {"type": "category", "values": [0, 1]}}}
    (credit / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")

    # the "customer model": a scikit-learn pipeline delivered as ONNX (onnx-predict)
    x, y = train[FEATURES].to_numpy(float), train.label.to_numpy()
    customer = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
    from skl2onnx import to_onnx
    onx = to_onnx(customer, x[:1].astype(np.float32), options={id(customer): {"zipmap": False}}, target_opset=17)
    (credit / "customer_model.onnx").write_bytes(onx.SerializeToString())
    predictions(customer, test).to_parquet(credit / "predictions_a.parquet", index=False)
    import xgboost as xgb  # the model a central party sends to the data site (compute-to-data)
    central = xgb.train({"objective": "binary:logistic", "max_depth": 3, "eta": 0.1, "seed": 0, "nthread": 1},
                        xgb.DMatrix(x, label=y, feature_names=FEATURES), 150)
    central.save_model(credit / "central_model.json")
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=0).fit(x, y)
    predictions(forest, test).to_parquet(credit / "predictions_b.parquet", index=False)

    # five seeds of the same training (seed-variability)
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    for seed in range(5):
        p = predictions(RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=seed).fit(x, y), test)
        acc = float((p.pred == p.label).mean())
        (runs / f"seed{seed}.json").write_text(json.dumps(report("classification-metrics", {"accuracy": acc}), indent=2) + "\n")

    # images: simple shapes; labels are ImageNet class indices (the pretrained model's classes)
    images = HERE / "images"
    images.mkdir(exist_ok=True)
    rows = []
    for i in range(12):
        img = Image.new("RGB", (96, 96), tuple(int(c) for c in rng.integers(0, 256, 3)))
        draw = ImageDraw.Draw(img)
        box = sorted(rng.integers(8, 88, 2).tolist()) + sorted(rng.integers(8, 88, 2).tolist())
        draw.ellipse([box[0], box[2], box[1] + 4, box[3] + 4], fill=tuple(int(c) for c in rng.integers(0, 256, 3)))
        img.save(images / f"img{i:02d}.png", optimize=False)
        rows.append({"file": f"img{i:02d}.png", "label": int(rng.choice([409, 417, 504, 892]))})  # analog clock, balloon, coffee mug, wall clock
    pd.DataFrame(rows).to_parquet(images / "labels.parquet", index=False)

    # a document corpus with judged queries (rag-retrieval-eval)
    topics = {
        "vpn": ("Remote access", ["The VPN client must be updated before connecting from home.",
                                  "Use multi-factor authentication when the VPN asks for a second factor.",
                                  "If the VPN drops, restart the client and check the network adapter."]),
        "leave": ("Leave policy", ["Annual leave requests are submitted at least two weeks in advance.",
                                   "Unused leave days can be carried over until the end of March.",
                                   "Sick leave longer than three days requires a medical certificate."]),
        "expenses": ("Travel expenses", ["Train tickets in second class are reimbursed for business trips.",
                                         "Hotel costs are covered up to the city's published limit per night.",
                                         "Submit receipts within one month after the trip ends."]),
        "printer": ("Printing", ["Print jobs are released at any office printer with your badge.",
                                 "Toner cartridges are ordered through the facility service desk.",
                                 "Double-sided printing is the default to save paper."]),
    }
    docs, queries = [], []
    for t, (title, sentences) in topics.items():
        for j, s in enumerate(sentences):
            docs.append({"doc_id": f"{t}-{j}", "text": f"{title}: {s}"})
    query_text = {
        "q1": ("How do I fix a dropped VPN connection?", ["vpn-2"]),
        "q2": ("Do I need a second factor for remote access?", ["vpn-1"]),
        "q3": ("How early must I request vacation?", ["leave-0"]),
        "q4": ("Can I keep leave days for next year?", ["leave-1"]),
        "q5": ("When do I need a doctor's note?", ["leave-2"]),
        "q6": ("Is first class rail travel reimbursed?", ["expenses-0"]),
        "q7": ("What is the deadline for travel receipts?", ["expenses-2"]),
        "q8": ("How much may a hotel cost?", ["expenses-1"]),
        "q9": ("How do I get my print job out of the printer?", ["printer-0"]),
        "q10": ("Where do I order toner?", ["printer-1"]),
        "q11": ("Which documents describe working from home securely?", ["vpn-0", "vpn-1", "vpn-2"]),
    }
    for qid, (text, rel) in query_text.items():
        queries.append({"query_id": qid, "text": text, "relevant": rel})
    search = HERE / "search"
    search.mkdir(exist_ok=True)
    pd.DataFrame(docs).to_parquet(search / "corpus.parquet", index=False)
    pd.DataFrame(queries).to_parquet(search / "queries.parquet", index=False)
    reviews(np.random.default_rng(11))
    print("test data written to", HERE)


POSITIVE = ["great", "excellent", "reliable", "comfortable", "fast", "sturdy", "intuitive", "quiet", "bright", "worth the price"]
NEGATIVE = ["broken", "flimsy", "slow", "noisy", "confusing", "overpriced", "uncomfortable", "dim", "unreliable", "disappointing"]
PRODUCTS = ["desk lamp", "kettle", "backpack", "keyboard", "office chair", "headset", "water bottle", "monitor stand"]
OPENERS = ["I bought the {p} last month.", "Got this {p} as a gift.", "Our team uses the {p} every day.",
           "The {p} arrived on time.", "Second {p} I own from this brand."]
CLOSERS = ["Would buy again.", "Not sure I would recommend it.", "Returned it after a week.",
           "It does the job.", "Five stars from me.", "Customer service was helpful."]


def reviews(rng: np.random.Generator, n_train: int = 1200, n_eval: int = 300, noise: float = 0.08) -> None:
    """Sentiment from the adjectives a review uses (mixed reviews lean on the majority);
    `noise` of the labels are flipped, so no model reaches 100%."""
    def one(i: int) -> dict:
        label = int(rng.random() < 0.5)
        own, other = (POSITIVE, NEGATIVE) if label else (NEGATIVE, POSITIVE)
        words = list(rng.choice(own, size=2, replace=False))
        if rng.random() < 0.3:  # a mixed review: one word of the other side
            words.append(str(rng.choice(other)))
        rng.shuffle(words)
        product = str(rng.choice(PRODUCTS))
        text = " ".join([str(rng.choice(OPENERS)).format(p=product), f"It is {', '.join(words[:-1])} and {words[-1]}.",
                         str(rng.choice(CLOSERS))])
        if rng.random() < noise:
            label = 1 - label
        return {"id": f"r{i:05d}", "text": text, "label": label}
    out = HERE / "reviews"
    out.mkdir(exist_ok=True)
    rows = [one(i) for i in range(n_train + n_eval)]
    train, ev = pd.DataFrame(rows[:n_train]), pd.DataFrame(rows[n_train:])
    train.to_parquet(out / "train.parquet", index=False)
    ev.to_parquet(out / "eval.parquet", index=False)
    # the production model: a keyword counter that misses mixed reviews now and then
    pos = ev["text"].str.count("|".join(POSITIVE))
    neg = ev["text"].str.count("|".join(NEGATIVE))
    score = 1 / (1 + np.exp(-(pos - neg) * 1.2 + rng.normal(0, 0.6, len(ev))))
    pd.DataFrame({"id": ev["id"], "pred": (score >= 0.5).astype(int), "label": ev["label"], "score": score}).to_parquet(
        out / "predictions_production.parquet", index=False)


if __name__ == "__main__":
    main()
