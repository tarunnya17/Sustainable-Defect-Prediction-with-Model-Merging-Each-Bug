"""Score every model once on the untouched test set (the only script that reads split == "test").

Models (all through the same code: common.predict_proba + common.metrics):
  base                        models/base, no fine-tuning (frozen random head): the floor
  spec_a, spec_b, joint       trained by train.py
  merged_avg, merged_ta, merged_ties, merged_dare_ties    made by merge.py (those that exist)
Baselines (scikit-learn, trained on the train rows only, natural class distribution):
  majority                    always the most common training class (probabilities = class shares)
  tfidf                       TF-IDF word 1-2-grams + char 2-4-grams, logistic regression
                              (same features as merge-defect-pred/src/compare.py)

Metrics: accuracy; precision, recall, F1 and one-vs-rest AUC per class (A, B, Other) and their
macro means; confusion matrix. Uncertainty: scipy.stats.bootstrap (1,000 resamples of test rows,
percentile 95% CI) for macro-F1 and macro-AUC, and for each model's difference to the joint model.
Every bootstrap call uses the same seed, so all models see the same resamples (paired).

Writes  <run>/results/test_metrics.json   metrics + CIs of every model
        <run>/results/test_probs.parquet  per-row test probabilities of every model

Usage:  .venv/bin/python src/evaluate.py --run-dir runs/<time> [--smoke]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoTokenizer

from common import (BASE, CLASSES, LOC, MODELS, ROOT, SEED, load_model, load_split, macro_f1, metrics,
                    pick_gpu, predict_proba, set_seed, tokenized, write_json)

MERGED = ["merged_avg", "merged_ta", "merged_ties", "merged_dare_ties"]
N_BOOT = 1000


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    tfidf = make_pipeline(
        make_union(TfidfVectorizer(token_pattern=r"[A-Za-z_]\w*|\d+|[^\sA-Za-z_\d]+", lowercase=False,
                                   ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False,
                                   min_df=2, sublinear_tf=True)),
        LogisticRegression(max_iter=3000, random_state=SEED))
    majority = DummyClassifier(strategy="prior")
    return {name: clf.fit(train.text, train.y).predict_proba(test.text)
            for name, clf in [("majority", majority), ("tfidf", tfidf)]}


def macro_auc(y, prob) -> float:
    return float(np.mean([roc_auc_score(y == k, prob[:, k]) for k in range(len(CLASSES))]))


def ci(stat) -> list[float]:
    """Percentile 95% CI of stat(row indices) over bootstrap resamples of the test rows."""
    res = bootstrap((ci.idx,), stat, n_resamples=N_BOOT, vectorized=False, method="percentile",
                    random_state=np.random.default_rng(SEED))
    return [round(float(res.confidence_interval.low), 4), round(float(res.confidence_interval.high), 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    settings = json.loads((run / "results" / "spec_a_train.json").read_text())["settings"]
    pick_gpu()
    set_seed(SEED)

    test = load_split("test", settings["input"], args.smoke)
    y = test.y.to_numpy()
    tok = AutoTokenizer.from_pretrained(BASE)
    test_ds = tokenized(test, tok)

    paths = {"base": BASE} | {m: run / "models" / m for m in MODELS + MERGED if (run / "models" / m).exists()}
    probs = baselines(load_split("train", settings["input"], args.smoke), test)
    for name, path in paths.items():
        probs[name] = predict_proba(load_model(path), test_ds, tok, run / "scratch")
        print(f"{name}: test macro-F1 {macro_f1(y, probs[name].argmax(1)):.4f}", flush=True)

    ci.idx = np.arange(len(y))
    joint = probs["joint"]
    results = {}
    for name, p in probs.items():
        m = metrics(y, p)
        # Independent recomputation of the headline numbers.
        assert np.isclose(m["accuracy"], (p.argmax(1) == y).mean())
        assert np.isclose(m["macro_f1"], f1_score(y, p.argmax(1), average="macro"))
        assert np.isclose(m["macro_auc"], roc_auc_score(y, p, multi_class="ovr", average="macro"))
        m["ci95"] = {"macro_f1": ci(lambda i: macro_f1(y[i], p[i].argmax(1))),
                     "macro_auc": ci(lambda i: macro_auc(y[i], p[i]))}
        if name not in ("joint", "majority"):
            m["diff_to_joint"] = {
                "macro_f1": round(m["macro_f1"] - macro_f1(y, joint.argmax(1)), 4),
                "macro_f1_ci95": ci(lambda i: macro_f1(y[i], p[i].argmax(1)) - macro_f1(y[i], joint[i].argmax(1))),
                "macro_auc": round(m["macro_auc"] - macro_auc(y, joint), 4),
                "macro_auc_ci95": ci(lambda i: macro_auc(y[i], p[i]) - macro_auc(y[i], joint[i]))}
        results[name] = m
        print(f"{name:17s} acc {m['accuracy']:.4f}  macro-P {m['macro_precision']:.4f}  "
              f"macro-R {m['macro_recall']:.4f}  macro-F1 {m['macro_f1']:.4f} {m['ci95']['macro_f1']}  "
              f"macro-AUC {m['macro_auc']:.4f}", flush=True)

    write_json(run / "results" / "test_metrics.json",
               {"rows": len(y), "class_counts": dict(zip(CLASSES, np.bincount(y, minlength=3).tolist())),
                "bootstrap": {"n_resamples": N_BOOT, "method": "percentile", "seed": SEED},
                "models": results})
    table = test[LOC + ["label", "y"]].copy()
    for name, p in probs.items():
        for k, c in enumerate(CLASSES):
            table[f"{name}_p_{c}"] = p[:, k]
    table.to_parquet(run / "results" / "test_probs.parquet", index=False)


if __name__ == "__main__":
    main()
