"""Compare runs that differ only in the key share (e.g. 0.8 against the 0.5 control) on the same test rows.

Reads only what train.py, merge.py and evaluate.py wrote (results/test_probs.parquet, *_train.json,
*_select.json, test_metrics.json); the test data itself is not read again. Checks first:
  - every run scored the same test rows;
  - the joint model, which doesn't depend on the key share, gave identical test probabilities
    in every run (determinism check).

Prints Markdown tables:
  1. Did the skew make specialists? Per-class test F1 of the two specialists (and the joint model).
  2. Test macro-F1 [95% CI] of every model, one column per run.
  3. Headline merge (best on validation) against the joint model and the ensemble, per run.
  4. Paired macro-F1 difference of each run minus the LAST run (pass the 0.5 control last), with
     95% CI, for the specialists, the ensemble, every merge and the headline merge.

Usage:  .venv/bin/python src/compare_runs.py --runs runs/<k80> runs/<k50>  >  reports/key_share_comparison.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import CLASSES, LOC, MERGED, ROOT, bootstrap_ci, headline_merge, macro_f1

SHOWN = ["spec_a", "spec_b", "joint", "ensemble"] + MERGED
NAMES = {"spec_a": "Specialist A", "spec_b": "Specialist B", "joint": "Joint baseline", "ensemble": "Ensemble",
         "merged_avg": "Merged: weight average", "merged_ta": "Merged: task arithmetic", "merged_ties": "Merged: TIES",
         "merged_dare_ties": "Merged: DARE-TIES", "headline": "Headline merge (best on validation)"}


def load(run: Path) -> dict:
    res = lambda name: json.loads((run / "results" / name).read_text())
    table = pd.read_parquet(run / "results" / "test_probs.parquet")
    probs = {m: table[[f"{m}_p_{c}" for c in CLASSES]].to_numpy() for m in SHOWN if f"{m}_p_A" in table}
    headline = headline_merge(run)
    return {"run": run, "share": res("spec_a_train.json")["settings"]["key_share"], "table": table,
            "probs": probs | {"headline": probs[headline]}, "headline": headline,
            "metrics": res("test_metrics.json")["models"]}


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, disable_numparse=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path, help="runs to compare; the last is the reference")
    args = ap.parse_args()
    runs = [load(r if r.is_absolute() else ROOT / r) for r in args.runs]
    first = runs[0]
    for r in runs[1:]:
        assert r["table"][LOC + ["y"]].equals(first["table"][LOC + ["y"]]), f"{r['run']}: different test rows"
        assert np.array_equal(r["probs"]["joint"], first["probs"]["joint"]), f"{r['run']}: joint model differs"
    y = first["table"].y.to_numpy()
    n = len(y)
    col = lambda r: f"{r['share']:.0%} (`{r['run'].name}`)"
    ci = lambda v, c: f"{v:.4f} [{c[0]:.3f}, {c[1]:.3f}]"
    listed = ", ".join(f"`{r['run'].relative_to(ROOT)}` (key share {r['share']:.0%})" for r in runs)
    out = ["# Key-share comparison", "",
           f"Runs: {listed}. Same {n} test rows in every run, and the joint model's test probabilities "
           f"are identical in every run (both checked).", ""]

    # 1. Did the skew make specialists? -----------------------------------------------
    rows = []
    for r in runs:
        for m in ["spec_a", "spec_b", "joint"]:
            per_class = f1_score(y, r["probs"][m].argmax(1), labels=[0, 1, 2], average=None)
            rows.append({"key share": f"{r['share']:.0%}", "model": NAMES[m], **{f"F1 {c}": f"{v:.4f}" for c, v in zip(CLASSES, per_class)}})
    out += ["## 1. Did the skew make specialists? (test F1 per class)", "", md(pd.DataFrame(rows)), ""]

    # 2. Macro-F1 of every model per run ------------------------------------------------
    rows = []
    for m in SHOWN + ["headline"]:
        row = {"model": NAMES[m]}
        for r in runs:
            p = r["probs"].get(m)
            row[col(r)] = "–" if p is None else ci(macro_f1(y, p.argmax(1)), bootstrap_ci(lambda i: macro_f1(y[i], p[i].argmax(1)), n))
            if m == "headline":
                row[col(r)] += f" ({NAMES[r['headline']].removeprefix('Merged: ')})"
        rows.append(row)
    out += ["## 2. Test macro-F1 [95% CI]", "", md(pd.DataFrame(rows)), ""]

    # 3. Headline merge against the joint model and the ensemble -------------------------
    rows = []
    for r in runs:
        m = r["metrics"][r["headline"]]
        rows.append({"key share": f"{r['share']:.0%}", "headline merge": NAMES[r["headline"]],
                     **{f"Δ macro F1 vs {name} [95% CI]": f"{m[key]['macro_f1']:+.4f} [{m[key]['macro_f1_ci95'][0]:+.3f}, {m[key]['macro_f1_ci95'][1]:+.3f}]"
                        for name, key in [("joint", "diff_to_joint"), ("ensemble", "diff_to_ensemble")]}})
    out += ["## 3. Headline merge vs. joint model (ceiling) and ensemble (two models)", "", md(pd.DataFrame(rows)), ""]

    # 4. Paired difference to the reference run (normally the 0.5 control) --------------
    ref = runs[-1]
    rows = []
    for m in ["spec_a", "spec_b", "ensemble"] + MERGED + ["headline"]:
        row = {"model": NAMES[m]}
        q = ref["probs"].get(m)
        for r in runs[:-1]:
            p = r["probs"].get(m)
            if p is None or q is None:
                row[f"{col(r)} − {col(ref)}"] = "–"
                continue
            d = macro_f1(y, p.argmax(1)) - macro_f1(y, q.argmax(1))
            c = bootstrap_ci(lambda i: macro_f1(y[i], p[i].argmax(1)) - macro_f1(y[i], q[i].argmax(1)), n)
            row[f"{col(r)} − {col(ref)}"] = f"{d:+.4f} [{c[0]:+.3f}, {c[1]:+.3f}]"
        rows.append(row)
    out += [f"## 4. Paired Δ macro-F1 against key share {ref['share']:.0%} [95% CI]", "",
            "Same test rows, same bootstrap resamples. A CI that excludes 0 means the key share changed the result.", "",
            md(pd.DataFrame(rows)), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
