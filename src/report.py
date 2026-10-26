"""Markdown tables for one run: data, training, merge selection, test results, diagnostics.

Reads only what train.py, merge.py and evaluate.py wrote into the run folder and prints the
tables (run_pilot.sh saves them as <run>/summary.md). reports/label_skew_report.md quotes them.

Usage:  .venv/bin/python src/report.py --run-dir runs/<time>  >  runs/<time>/summary.md
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from common import CLASSES, DATA, MODELS, ROOT, headline_merge

NAMES = {"majority": "Majority class", "tfidf": "TF-IDF + logistic regression", "base": "CodeBERT, no fine-tuning",
         "joint": "Joint baseline (all training rows)", "ensemble": "Ensemble of the two specialists (mean probabilities)",
         "merged_avg": "Merged: weight average (mergekit linear)", "merged_ta": "Merged: task arithmetic",
         "merged_ties": "Merged: TIES", "merged_dare_ties": "Merged: DARE-TIES"}
METHODS = ["avg", "ta", "ties", "dare_ties"]


def f(x, d=4):
    return f"{x:.{d}f}"


def fd(d: dict | None) -> str:
    """A paired macro-F1 difference with its CI, or '–'."""
    return f"{d['macro_f1']:+.4f} [{d['macro_f1_ci95'][0]:+.3f}, {d['macro_f1_ci95'][1]:+.3f}]" if d else "–"


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, disable_numparse=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    res = lambda name: json.loads((run / "results" / name).read_text())
    s = res("spec_a_train.json")["settings"]
    share = s["key_share"]
    names = NAMES | {"spec_a": f"Specialist A ({share:.0%} of A rows)", "spec_b": f"Specialist B ({share:.0%} of B rows)"}
    out = [f"# Results: `{run.relative_to(ROOT)}` (key share {share:.0%})", ""]

    # Data ---------------------------------------------------------------------------
    df = pd.read_parquet(DATA, columns=["split", "y"])
    counts = pd.crosstab(df.split, df.y).reindex(["train", "val", "test"]).rename(columns=dict(enumerate(CLASSES)))
    counts.insert(0, "split", counts.index)
    counts["rows"] = counts[CLASSES].sum(axis=1)
    out += ["## Data and split", "", md(counts.astype(str)), ""]

    # Training -----------------------------------------------------------------------
    rows = []
    for m in MODELS:
        r = res(f"{m}_train.json")
        rows.append({"model": names[m], "training rows A / B / Other": " / ".join(f"{v:,}" for v in r["train_rows"].values()),
                     "rows": f"{sum(r['train_rows'].values()):,}",
                     "epochs run": r["settings"]["epochs_run"], "best epoch": r["best_epoch"],
                     "val macro-F1": f(r["best_val_macro_f1"]), "minutes": f(r["minutes"], 1)})
    out += ["## Training (identical settings, only the training rows differ)", "",
            f"Label-skewed split (`common.specialist_rows`), key share {share:.0%}: each specialist gets {share:.0%} of "
            f"its own class, {1 - share:.0%} of the other specialist's class and half of Other (stratified by bug type); "
            f"the two parts don't overlap and together are the joint model's rows. "
            f"Input `{s['input']}`, start `{s['base']}` (shared 3-class head, frozen), plain cross-entropy, AdamW ({s['optimizer']}), "
            f"lr {s['lr']}, batch {s['batch_size']}, weight decay {s['weight_decay']}, linear schedule with "
            f"{s['warmup']:.0%} warm-up, max {s['epochs']} epochs, early stopping on validation macro-F1 "
            f"(patience {s['patience']}), max_len {s['max_len']}, bf16, seed {s['seed']}.", "",
            md(pd.DataFrame(rows)), ""]
    for m in MODELS:
        h = pd.DataFrame(res(f"{m}_train.json")["history"]).drop(columns="step")
        out += [f"<details><summary>{names[m]}: per-epoch history</summary>", "", md(h.astype(str)), "", "</details>", ""]

    # Merge selection ----------------------------------------------------------------
    sel = {m: res(f"merged_{m}_select.json") for m in METHODS if (run / "results" / f"merged_{m}_select.json").exists()}
    headline = headline_merge(run)
    rows = [{"method": names[f"merged_{m}"], "mergekit merge_method": r["mergekit_method"],
             "normalize": str(r["mergekit_config"].get("parameters", {}).get("normalize", "–")),
             "chosen on validation": ", ".join(f"{k} {v}" for k, v in r["selected"].items()) or "weights 0.5 / 0.5",
             "val macro-F1": f(r["best_val_macro_f1"]), "settings tried": len(r["grid"])} for m, r in sel.items()]
    out += ["## Merging (mergekit; settings chosen on validation macro-F1)", "", md(pd.DataFrame(rows)), "",
            f"Headline merge (best validation macro-F1): **{names[headline]}**.", ""]
    chk = next(iter(sel.values()))["sanity_check_spec_a_alone"]
    out += ["Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: " +
            ", ".join(f"{m}: max weight diff {c['max_abs_weight_diff']:.1e}, same predicted class on every row {c['same_predictions']} (max prob diff {c['max_abs_prob_diff']:.1e}, bf16 inference)"
                      for m, c in chk.items()), ""]
    if "ta" in sel:
        g = pd.DataFrame(sel["ta"]["grid"])
        out += ["Task arithmetic, validation macro-F1 by λ:", "",
                md(pd.DataFrame([["val macro-F1"] + [f(v) for v in g.val_macro_f1]], columns=["λ"] + [str(l) for l in g["lambda"]])), ""]
    for m in ["ties", "dare_ties"]:
        if m in sel:
            g = pd.DataFrame(sel[m]["grid"]).pivot(index="density", columns="lambda", values="val_macro_f1")
            g = g.map(f).reset_index().rename(columns={"density": "density \\ λ"})
            g.columns = [str(c) for c in g.columns]
            out += [f"{names['merged_' + m]}, validation macro-F1 (rows: density, columns: λ):", "", md(g.astype(str)), ""]

    # Test results -------------------------------------------------------------------
    tm = res("test_metrics.json")
    models = tm["models"]
    order = [m for m in ["majority", "tfidf", "base", "spec_a", "spec_b", "joint", "ensemble", "merged_avg",
                         "merged_ta", "merged_ties", "merged_dare_ties"] if m in models]
    rows = []
    for m in order:
        r = models[m]
        rows.append({"model": names[m] + (" (headline)" if m == headline else ""), "accuracy": f(r["accuracy"]),
                     "macro precision": f(r["macro_precision"]), "macro recall": f(r["macro_recall"]),
                     "macro F1 [95% CI]": f"{f(r['macro_f1'])} [{f(r['ci95']['macro_f1'][0], 3)}, {f(r['ci95']['macro_f1'][1], 3)}]",
                     "macro AUC [95% CI]": f"{f(r['macro_auc'])} [{f(r['ci95']['macro_auc'][0], 3)}, {f(r['ci95']['macro_auc'][1], 3)}]",
                     "Δ macro F1 vs joint [95% CI]": fd(r.get("diff_to_joint")),
                     "Δ macro F1 vs ensemble [95% CI]": fd(r.get("diff_to_ensemble"))})
    cc = tm["class_counts"]
    out += [f"## Test results ({tm['rows']} rows: A {cc['A']}, B {cc['B']}, Other {cc['Other']})", "",
            f"Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the softmax probabilities. "
            f"CIs: paired percentile bootstrap, {tm['bootstrap']['n_resamples']} resamples of the test rows.", "",
            md(pd.DataFrame(rows)), ""]
    for metric in ["precision", "recall", "f1", "auc"]:
        t = pd.DataFrame([{"model": names[m], **{c: f(models[m]["per_class"][c][metric]) for c in CLASSES}} for m in order])
        out += [f"Per class, {metric}:", "", md(t), ""]
    out += ["Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):", ""]
    for m in order[2:]:
        out += [f"- {names[m]}: `{models[m]['confusion']}`"]
    out += [""]

    # Diagnostics --------------------------------------------------------------------
    tv = res("task_vectors.json")
    out += ["## Task vectors (encoder only, τ = fine-tuned − base)", "",
            md(pd.DataFrame([{"‖τ_A‖": f(tv["norm"]["spec_a"], 3), "‖τ_B‖": f(tv["norm"]["spec_b"], 3),
                              "‖τ_joint‖": f(tv["norm"]["joint"], 3), "cos(τ_A, τ_B)": f(tv["cos_A_B"], 3),
                              "cos(τ_A, τ_joint)": f(tv["cos_A_joint"], 3), "cos(τ_B, τ_joint)": f(tv["cos_B_joint"], 3),
                              "cos(τ_A+τ_B, τ_joint)": f(tv["cos_A+B_joint"], 3),
                              "opposite signs, A vs B": f(tv["sign_conflict_share_A_B"], 3)}])), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
