"""Score every model once on the untouched test set (the only script that reads split == "test").

3-class models (all measured by common.metrics):
  base                        models/base, no fine-tuning (frozen random head), softmax: the floor
  joint                       trained by train.py on all rows, softmax
  ensemble                    both specialists run separately: Specialist A's own logit and Specialist
                              B's own logit, each with its Platt calibration from train.py, combined by
                              common.combine_ovr. Runs two models: the bound for a merge (Git Re-Basin, ZipIt!)
  merged_avg, merged_ta, merged_ties, merged_dare_ties    made by merge.py (those that exist): ONE
                              forward pass, outputs 0 and 1 with the calibration chosen in merge.py,
                              combined by common.combine_ovr
Baselines (scikit-learn, trained on all train rows, natural class distribution):
  majority                    always the most common training class (probabilities = class shares)
  tfidf                       TF-IDF word 1-2-grams + char 2-4-grams, logistic regression
                              (same features as merge-defect-pred/src/compare.py)
Specialists alone (spec_a, spec_b) are binary detectors of their own class, so they are scored
as such (common.specialist_metrics): AUC, precision / recall / F1, and the share of each true
class's rows they claim. The ensemble and the merges are also scored without calibration (plain
sigmoid), macro-F1 only, to show what the calibration adds.

Metrics: accuracy; precision, recall, F1 and one-vs-rest AUC per class (A, B, Other) and their
macro means; confusion matrix. Uncertainty: scipy.stats.bootstrap (1,000 resamples of test rows,
percentile 95% CI) for macro-F1 and macro-AUC, for each model's difference to the joint model,
and for each merged model's difference to the ensemble. Every bootstrap call uses the same seed,
so all models see the same resamples (paired).

Energy: one CodeCarbon block ("evaluate", task "all"). Evaluation is not part of any route's cost
(energy_report.py); it is recorded so that the run's total is complete.

Writes  <run>/results/test_metrics.json   metrics + CIs of every model, specialists, uncalibrated scores
        <run>/results/test_probs.parquet  per-row test probabilities of every 3-class model, plus each
                                          specialist's own logit (spec_*_z) and calibrated p (spec_*_p)
        <run>/results/energy.csv, wall.csv  energy row of the block, the script's wall time

Usage:  .venv/bin/python src/evaluate.py --run-dir runs/<time> [--smoke]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoTokenizer

from common import (BASE, CLASSES, LOC, MERGED, MODELS, N_BOOT, OWN, ROOT, SEED, bootstrap_ci, combine_ovr,
                    energy_tracker, load_model, load_split, log_wall, macro_auc, macro_f1, measured, metrics,
                    pick_gpu, platt, predict_logits, set_seed, specialist_metrics, tokenized, write_json)


def make_tfidf():
    """The TF-IDF baseline, not fitted yet (energy_bench.py uses it too)."""
    return make_pipeline(
        make_union(TfidfVectorizer(token_pattern=r"[A-Za-z_]\w*|\d+|[^\sA-Za-z_\d]+", lowercase=False,
                                   ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False,
                                   min_df=2, sublinear_tf=True)),
        LogisticRegression(max_iter=3000, random_state=SEED))


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    majority = DummyClassifier(strategy="prior")
    return {name: clf.fit(train.text, train.y).predict_proba(test.text)
            for name, clf in [("majority", majority), ("tfidf", make_tfidf())]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    settings = json.loads((run / "results" / "spec_a_train.json").read_text())["settings"]
    pick_gpu()
    set_seed(SEED)
    tracker = energy_tracker("evaluate")
    with measured(tracker, run, "evaluate", "all", settings["seed"]):
        score_all(run, settings, args.smoke)
    log_wall(run, "evaluate", settings["seed"])


def score_all(run: Path, settings: dict, smoke: bool) -> None:
    """Everything evaluate.py measures and writes (see the module docstring)."""
    res = lambda name: json.loads((run / "results" / name).read_text())
    test = load_split("test", settings["input"], smoke)
    y = test.y.to_numpy()
    tok = AutoTokenizer.from_pretrained(BASE)
    test_ds = tokenized(test, tok)

    paths = {"base": BASE} | {m: run / "models" / m for m in MODELS + MERGED if (run / "models" / m).exists()}
    logits = {name: predict_logits(load_model(path), test_ds, tok, run / "scratch") for name, path in paths.items()}

    # Specialists alone: binary detectors of their own class.
    cal = {m: res(f"{m}_train.json")["platt"] for m in OWN}
    z = {m: logits[m][:, k] for m, k in OWN.items()}
    specialists = {m: specialist_metrics(z[m], y, k, cal[m]) for m, k in OWN.items()}
    for m, s in specialists.items():
        print(f"{m}: own-class AUC {s['auc']:.4f}  P {s['precision']:.4f}  R {s['recall']:.4f}  F1 {s['f1']:.4f}  "
              f"claims per true class {s['claim_rate']}", flush=True)

    # 3-class models.
    probs = baselines(load_split("train", settings["input"], smoke), test)
    probs["base"], probs["joint"] = softmax(logits["base"], axis=1), softmax(logits["joint"], axis=1)
    probs["ensemble"] = combine_ovr(z["spec_a"], z["spec_b"], cal["spec_a"], cal["spec_b"])
    raw = {"ensemble": combine_ovr(z["spec_a"], z["spec_b"])}
    for m in MERGED:
        if m in logits:
            c = res(f"{m}_select.json")["platt"]
            probs[m] = combine_ovr(logits[m][:, 0], logits[m][:, 1], c["A"], c["B"])
            raw[m] = combine_ovr(logits[m][:, 0], logits[m][:, 1])

    n = len(y)

    def diff(p: np.ndarray, q: np.ndarray) -> dict:
        """Paired difference p - q in macro-F1 and macro-AUC, with bootstrap CIs."""
        return {"macro_f1": round(macro_f1(y, p.argmax(1)) - macro_f1(y, q.argmax(1)), 4),
                "macro_f1_ci95": bootstrap_ci(lambda i: macro_f1(y[i], p[i].argmax(1)) - macro_f1(y[i], q[i].argmax(1)), n),
                "macro_auc": round(macro_auc(y, p) - macro_auc(y, q), 4),
                "macro_auc_ci95": bootstrap_ci(lambda i: macro_auc(y[i], p[i]) - macro_auc(y[i], q[i]), n)}

    results = {}
    for name, p in probs.items():
        m = metrics(y, p)
        # Independent recomputation of the headline numbers.
        assert np.isclose(m["accuracy"], (p.argmax(1) == y).mean())
        assert np.isclose(m["macro_f1"], f1_score(y, p.argmax(1), average="macro"))
        assert np.isclose(m["macro_auc"], roc_auc_score(y, p, multi_class="ovr", average="macro"))
        m["ci95"] = {"macro_f1": bootstrap_ci(lambda i: macro_f1(y[i], p[i].argmax(1)), n),
                     "macro_auc": bootstrap_ci(lambda i: macro_auc(y[i], p[i]), n)}
        if name not in ("joint", "majority"):
            m["diff_to_joint"] = diff(p, probs["joint"])
        if name in MERGED:
            m["diff_to_ensemble"] = diff(p, probs["ensemble"])
        results[name] = m
        print(f"{name:17s} acc {m['accuracy']:.4f}  macro-P {m['macro_precision']:.4f}  "
              f"macro-R {m['macro_recall']:.4f}  macro-F1 {m['macro_f1']:.4f} {m['ci95']['macro_f1']}  "
              f"macro-AUC {m['macro_auc']:.4f}", flush=True)
    uncalibrated = {name: round(macro_f1(y, p.argmax(1)), 4) for name, p in raw.items()}
    print("macro-F1 without calibration:", uncalibrated)

    write_json(run / "results" / "test_metrics.json",
               {"rows": n, "class_counts": dict(zip(CLASSES, np.bincount(y, minlength=3).tolist())),
                "bootstrap": {"n_resamples": N_BOOT, "method": "percentile", "seed": SEED},
                "models": results, "specialists": specialists, "macro_f1_uncalibrated": uncalibrated})
    table = test[LOC + ["label", "y"]].copy()
    for name, p in probs.items():
        for k, c in enumerate(CLASSES):
            table[f"{name}_p_{c}"] = p[:, k]
    for m in OWN:
        table[f"{m}_z"], table[f"{m}_p"] = z[m], platt(z[m], cal[m])
    table.to_parquet(run / "results" / "test_probs.parquet", index=False)


if __name__ == "__main__":
    main()
