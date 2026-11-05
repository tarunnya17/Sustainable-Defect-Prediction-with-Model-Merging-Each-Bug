"""Markdown tables for one run: data, training, specialist checks, merge selection, test results, diagnostics.

Reads only what train.py, merge.py and evaluate.py wrote into the run folder and prints the
tables (run_pilot.sh saves them as <run>/summary.md). reports/ovr_specialists_report.md quotes them.

Checks fixed before the first full run (2026-10-28):
  G1  each specialist learns its class: own-class validation AUC >= the joint model's one-vs-rest
      validation AUC for that class - 0.01
  G2  no "everything is mine": on validation, each specialist claims (calibrated p >= 0.5) at most
      10% of every other class's rows
  G3  merging pays off: the headline merge's test macro-F1 is at most 0.02 below the ensemble's

Usage:  .venv/bin/python src/report.py --run-dir runs/<time>  >  runs/<time>/summary.md
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from common import CLASSES, DATA, MODELS, OWN, ROOT, energy_rows, headline_merge

NAMES = {"majority": "Majority class", "tfidf": "TF-IDF + logistic regression", "base": "CodeBERT, no fine-tuning",
         "spec_a": "Specialist A (is it A?)", "spec_b": "Specialist B (is it B?)",
         "joint": "Joint baseline (all training rows, 3 labels)",
         "ensemble": "Ensemble: both specialists run separately",
         "merged_avg": "Merged: weight average (mergekit linear)", "merged_ta": "Merged: task arithmetic",
         "merged_ties": "Merged: TIES", "merged_dare_ties": "Merged: DARE-TIES"}
METHODS = ["avg", "ta", "ties", "dare_ties"]
G1_MARGIN, G2_MAX_CLAIM, G3_MARGIN = 0.01, 0.10, 0.02


def f(x, d=4):
    return f"{x:.{d}f}"


def fd(d: dict | None) -> str:
    """A paired macro-F1 difference with its CI, or '–'."""
    return f"{d['macro_f1']:+.4f} [{d['macro_f1_ci95'][0]:+.3f}, {d['macro_f1_ci95'][1]:+.3f}]" if d else "–"


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, disable_numparse=True)


def claims(s: dict) -> dict:
    return {f"claims {c} rows": f(s["claim_rate"][c], 3) for c in CLASSES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    res = lambda name: json.loads((run / "results" / name).read_text())
    s = res("spec_a_train.json")["settings"]
    train = {m: res(f"{m}_train.json") for m in MODELS}
    out = [f"# Results: `{run.relative_to(ROOT)}` (one-vs-rest specialists, {s['neg_ratio']:g} 'not mine' row per own row)", ""]

    # Data ---------------------------------------------------------------------------
    df = pd.read_parquet(DATA, columns=["split", "y"])
    counts = pd.crosstab(df.split, df.y).reindex(["train", "val", "test"]).rename(columns=dict(enumerate(CLASSES)))
    counts.insert(0, "split", counts.index)
    counts["rows"] = counts[CLASSES].sum(axis=1)
    out += ["## Data and split", "", md(counts.astype(str)), ""]

    # Training -----------------------------------------------------------------------
    rows = []
    for m, r in train.items():
        rows.append({"model": NAMES[m], "loss": r["settings"]["loss"],
                     "training rows A / B / Other": " / ".join(f"{v:,}" for v in r["train_rows"].values()),
                     "rows": f"{sum(r['train_rows'].values()):,}",
                     "epochs run": r["settings"]["epochs_run"], "best epoch": r["best_epoch"],
                     "early stopping on": {"own_auc": "val own-class AUC", "macro_f1": "val macro-F1"}[r["val_metric"]],
                     "best value": f(r["best_val"]), "minutes": f(r["minutes"], 1)})
    out += ["## Training (identical settings; the specialists differ in rows and loss)", "",
            f"Each specialist sees every training row of its own class (\"mine\") and {s['neg_ratio']:g}× as many other "
            f"rows (\"not mine\"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on "
            f"its own head output only (A: output 0, B: output 1). The joint model learns all 3 labels on all rows. "
            f"Input `{s['input']}`, start `{s['base']}` (shared 3-output head, frozen), AdamW ({s['optimizer']}), "
            f"lr {s['lr']}, batch {s['batch_size']}, weight decay {s['weight_decay']}, linear schedule with "
            f"{s['warmup']:.0%} warm-up, max {s['epochs']} epochs, early stopping with patience {s['patience']}, "
            f"max_len {s['max_len']}, bf16, seed {s['seed']}.", "",
            md(pd.DataFrame(rows)), ""]
    for m, r in train.items():
        h = pd.DataFrame(r["history"]).drop(columns="step")
        out += [f"<details><summary>{NAMES[m]}: per-epoch history</summary>", "", md(h.astype(str)), "", "</details>", ""]

    # Specialist checks on validation (G1, G2) ----------------------------------------
    rows = []
    for m, k in OWN.items():
        v, c = train[m]["val"], CLASSES[k]
        joint_auc = train["joint"]["val"]["per_class"][c]["auc"]
        worst = max(v["claim_rate"][o] for o in CLASSES if o != c)
        rows.append({"specialist": NAMES[m], "own-class AUC": f(v["auc"]), "joint's AUC, same class": f(joint_auc),
                     "G1": "pass" if v["auc"] >= joint_auc - G1_MARGIN else "FAIL",
                     "precision": f(v["precision"]), "recall": f(v["recall"]), "F1": f(v["f1"]), **claims(v),
                     "G2": "pass" if worst <= G2_MAX_CLAIM else "FAIL",
                     "Platt [coef, intercept]": ", ".join(f(x, 3) for x in train[m]["platt"])})
    out += ["## Specialists on validation (checks G1 and G2)", "",
            f"G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − {G1_MARGIN}. "
            f"G2: claims (calibrated p ≥ 0.5) at most {G2_MAX_CLAIM:.0%} of every other class's rows; a specialist "
            f"that learned \"everything is mine\" claims 100%.", "", md(pd.DataFrame(rows)), ""]

    # Merge selection ----------------------------------------------------------------
    sel = {m: res(f"merged_{m}_select.json") for m in METHODS if (run / "results" / f"merged_{m}_select.json").exists()}
    headline = headline_merge(run)
    rows = [{"method": NAMES[f"merged_{m}"], "mergekit merge_method": r["mergekit_method"],
             "normalize": str(r["mergekit_config"].get("parameters", {}).get("normalize", "–")),
             "chosen on validation": ", ".join(f"{k} {v}" for k, v in r["selected"].items()) or "weights 0.5 / 0.5",
             "val macro-F1": f(r["best_val_macro_f1"]), "val macro-F1 uncalibrated": f(r["best_val_macro_f1_raw"]),
             "settings tried": len(r["grid"])} for m, r in sel.items()]
    out += ["## Merging (mergekit; settings chosen on validation macro-F1)", "",
            "Each merge reads outputs 0 (A) and 1 (B) in one forward pass. They are Platt-calibrated on validation and "
            "combined into p_A, p_B and p_Other = (1 − p_A)(1 − p_B) (`common.combine_ovr`); prediction = argmax.", "",
            md(pd.DataFrame(rows)), "",
            f"Headline merge (best validation macro-F1): **{NAMES[headline]}**.", ""]
    chk = next(iter(sel.values()))["sanity_check_spec_a_alone"]
    out += ["Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: " +
            ", ".join(f"{m}: max weight diff {c['max_abs_weight_diff']:.1e}, same mine / not-mine call on every row {c['same_predictions']} (max logit diff {c['max_abs_logit_diff']:.1e}, bf16 inference)"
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
            out += [f"{NAMES['merged_' + m]}, validation macro-F1 (rows: density, columns: λ):", "", md(g.astype(str)), ""]

    # Test results -------------------------------------------------------------------
    tm = res("test_metrics.json")
    models = tm["models"]
    cc = tm["class_counts"]
    out += [f"## Test results ({tm['rows']} rows: A {cc['A']}, B {cc['B']}, Other {cc['Other']})", ""]
    rows = [{"specialist": NAMES[m], "own-class AUC": f(sp["auc"]), "precision": f(sp["precision"]),
             "recall": f(sp["recall"]), "F1": f(sp["f1"]), **claims(sp)} for m, sp in tm["specialists"].items()]
    out += ["Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):", "", md(pd.DataFrame(rows)), ""]

    order = [m for m in ["majority", "tfidf", "base", "joint", "ensemble", "merged_avg",
                         "merged_ta", "merged_ties", "merged_dare_ties"] if m in models]
    rows = []
    for m in order:
        r = models[m]
        rows.append({"model": NAMES[m] + (" (headline)" if m == headline else ""), "accuracy": f(r["accuracy"]),
                     "macro precision": f(r["macro_precision"]), "macro recall": f(r["macro_recall"]),
                     "macro F1 [95% CI]": f"{f(r['macro_f1'])} [{f(r['ci95']['macro_f1'][0], 3)}, {f(r['ci95']['macro_f1'][1], 3)}]",
                     "macro AUC [95% CI]": f"{f(r['macro_auc'])} [{f(r['ci95']['macro_auc'][0], 3)}, {f(r['ci95']['macro_auc'][1], 3)}]",
                     "Δ macro F1 vs joint [95% CI]": fd(r.get("diff_to_joint")),
                     "Δ macro F1 vs ensemble [95% CI]": fd(r.get("diff_to_ensemble"))})
    g3 = models[headline]["diff_to_ensemble"]["macro_f1"]
    out += ["3-class models. Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the probabilities. "
            f"CIs: paired percentile bootstrap, {tm['bootstrap']['n_resamples']} resamples of the test rows.", "",
            md(pd.DataFrame(rows)), "",
            f"**G3** (headline merge at most {G3_MARGIN} macro-F1 below the ensemble): Δ {g3:+.4f} → "
            f"**{'pass' if g3 >= -G3_MARGIN else 'FAIL'}**.", ""]
    rows = [{"model": NAMES[m], "macro F1 uncalibrated (plain sigmoid)": f(v), "macro F1 calibrated": f(models[m]["macro_f1"])}
            for m, v in tm["macro_f1_uncalibrated"].items()]
    out += ["What the calibration adds:", "", md(pd.DataFrame(rows)), ""]
    for metric in ["precision", "recall", "f1", "auc"]:
        t = pd.DataFrame([{"model": NAMES[m], **{c: f(models[m]["per_class"][c][metric]) for c in CLASSES}} for m in order])
        out += [f"Per class, {metric}:", "", md(t), ""]
    out += ["Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):", ""]
    for m in order[2:]:
        out += [f"- {NAMES[m]}: `{models[m]['confusion']}`"]
    out += [""]

    # Diagnostics --------------------------------------------------------------------
    tv = res("task_vectors.json")
    out += ["## Task vectors (encoder only, τ = fine-tuned − base)", "",
            md(pd.DataFrame([{"‖τ_A‖": f(tv["norm"]["spec_a"], 3), "‖τ_B‖": f(tv["norm"]["spec_b"], 3),
                              "‖τ_joint‖": f(tv["norm"]["joint"], 3), "cos(τ_A, τ_B)": f(tv["cos_A_B"], 3),
                              "cos(τ_A, τ_joint)": f(tv["cos_A_joint"], 3), "cos(τ_B, τ_joint)": f(tv["cos_B_joint"], 3),
                              "cos(τ_A+τ_B, τ_joint)": f(tv["cos_A+B_joint"], 3),
                              "opposite signs, A vs B": f(tv["sign_conflict_share_A_B"], 3)}])), ""]

    # Energy -------------------------------------------------------------------------
    if (run / "results" / "energy.csv").exists():
        e = energy_rows(run).query("stage != 'bench'")
        g = e.groupby("stage", sort=False)     # stages in the order they ran
        t = pd.DataFrame({"minutes": g.duration.sum() / 60, "GPU kWh": g.gpu_energy.sum(), "CPU kWh": g.cpu_energy.sum(),
                          "RAM kWh": g.ram_energy.sum(), "total kWh": g.energy_consumed.sum(),
                          "most foreign GPU processes": g.foreign_gpu_procs.max(),
                          "most foreign CPU cores": g.foreign_cpu_cores.max()})
        t["mean GPU W"] = 3.6e6 * t["GPU kWh"] / (60 * t.minutes)
        t = t.reset_index()
        for c in ["GPU kWh", "CPU kWh", "RAM kWh", "total kWh"]:
            t[c] = t[c].map(lambda x: f(x, 4))
        t[["minutes", "mean GPU W"]] = t[["minutes", "mean GPU W"]].map(lambda x: f(x, 1))
        machine = res("machine.json") if (run / "results" / "machine.json").exists() else {}
        cc = machine.get("codecarbon", {})
        out += ["## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)", "",
                f"Host {machine.get('host', '?')}. GPU {cc.get('gpu', '?')}; CPU {cc.get('cpu', '?')}; RAM {cc.get('ram', '?')}. "
                "\"check\" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and "
                "CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.", "",
                md(t.astype(str)), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
