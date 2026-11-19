"""Compare the k = 3 disjoint runs with the overlapped runs of the same seed (reports/k3_settings_rationale.md).

Both settings share Specialist C and the 4-class joint model (the disjoint run copies them), so a
pair differs only in Specialists A and B: overlapped A and B saw C rows as "not mine", disjoint A and
B never saw a C row. Reads only what train.py and evaluate.py wrote (test_probs.parquet,
test_metrics.json, *_train.json, *_select.json); the test data is not read again.

Checks for every pair, before any table:
  - same test rows (location columns and labels);
  - Specialist C's test logits and the joint model's test probabilities identical in both runs;
  - disjoint Specialists A and B saw 0 C rows (training and early-stopping validation); overlapped saw some.

Tables (Markdown):
  1. Test macro-F1 [95% CI] of the joint model and every merge, per seed and setting, and the paired
     difference disjoint − overlapped [95% CI] (same bootstrap resamples, common.bootstrap_ci).
  2. The class C view: share of C test rows that Specialists A and B claim (calibrated p >= 0.5), and
     the headline merge's precision / recall / F1 for C and the C rows it gives to A and B.
  3. Mean ± SD over the seeds of the headline merge's difference.

Usage:  .venv/bin/python src/compare_settings.py --pairs runs/<dis s42> runs/<ovl s42> [runs/<dis s43> runs/<ovl s43> ...]
        > reports/k3_overlapped_vs_disjoint.md      (run with K=3)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import CLASSES, K, LOC, MERGED, OWN, ROOT, bootstrap_ci, headline_merge, macro_f1

NAMES = {"joint": "Joint (4 classes)", "merged_avg": "Merged: weight average", "merged_ta": "Merged: task arithmetic",
         "merged_ties": "Merged: TIES", "merged_dare_ties": "Merged: DARE-TIES", "headline": "Headline merge"}


def load(run: Path) -> dict:
    res = lambda name: json.loads((run / "results" / name).read_text())
    table = pd.read_parquet(run / "results" / "test_probs.parquet")
    probs = {m: table[[f"{m}_p_{c}" for c in CLASSES]].to_numpy() for m in ["joint"] + MERGED if f"{m}_p_A" in table}
    headline = headline_merge(run)
    train = {m: res(f"{m}_train.json") for m in OWN}
    return {"run": run, "seed": train["spec_a"]["settings"]["seed"], "table": table,
            "setting": train["spec_a"]["settings"].get("setting", "overlapped"),
            "probs": probs | {"headline": probs[headline]}, "headline": headline, "train": train,
            "test": res("test_metrics.json")}


def md(rows) -> str:
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def main() -> None:
    assert K == 3, "run with K=3"
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, type=Path, help="disjoint run, overlapped run, ... (same seed)")
    args = ap.parse_args()
    assert len(args.pairs) % 2 == 0, "--pairs takes runs two by two: disjoint, overlapped"
    runs = [load(p if p.is_absolute() else ROOT / p) for p in args.pairs]
    pairs = list(zip(runs[0::2], runs[1::2]))

    for d, o in pairs:
        assert (d["setting"], o["setting"]) == ("disjoint", "overlapped"), f"{d['run'].name}, {o['run'].name}: order"
        assert d["seed"] == o["seed"], f"{d['run'].name}, {o['run'].name}: different seeds"
        assert d["table"][LOC + ["y"]].equals(o["table"][LOC + ["y"]]), "different test rows"
        assert np.array_equal(d["table"].spec_c_z, o["table"].spec_c_z), "Specialist C differs"
        assert np.array_equal(d["probs"]["joint"], o["probs"]["joint"]), "joint model differs"
        for m in ["spec_a", "spec_b"]:
            assert sum(d["train"][m]["c_rows_seen"].values()) == 0, f"disjoint {m} saw C rows"
            assert o["train"][m]["c_rows_seen"]["train"] > 0, f"overlapped {m} saw no C row"

    y = pairs[0][0]["table"].y.to_numpy()
    n, c = len(y), CLASSES.index("C")
    out = ["# k = 3: disjoint vs overlapped (same seed, same test rows)", "",
           "Pairs: " + "; ".join(f"seed {d['seed']}: `{d['run'].relative_to(ROOT)}` (disjoint) vs "
                                 f"`{o['run'].relative_to(ROOT)}` (overlapped)" for d, o in pairs) + ".", "",
           f"Checked for every pair: the same {n} test rows; Specialist C and the joint model identical; disjoint "
           "Specialists A and B saw 0 C rows, overlapped ones saw " +
           ", ".join(f"A {o['train']['spec_a']['c_rows_seen']['train']:,} / B {o['train']['spec_b']['c_rows_seen']['train']:,}"
                     for _, o in pairs[:1]) + " C training rows.", ""]

    # 1. Macro-F1 per seed and setting, and the paired difference ------------------------------
    rows, deltas = [], []
    for d, o in pairs:
        for m in ["joint", "headline"] + MERGED:
            p, q = d["probs"].get(m), o["probs"].get(m)
            if p is None or q is None:
                continue
            f = lambda x: f"{macro_f1(y, x.argmax(1)):.4f} {bootstrap_ci(lambda i: macro_f1(y[i], x[i].argmax(1)), n)}"
            delta = macro_f1(y, p.argmax(1)) - macro_f1(y, q.argmax(1))
            ci = bootstrap_ci(lambda i: macro_f1(y[i], p[i].argmax(1)) - macro_f1(y[i], q[i].argmax(1)), n)
            name = NAMES[m] + (f" ({NAMES[d['headline']].removeprefix('Merged: ')} / "
                               f"{NAMES[o['headline']].removeprefix('Merged: ')})" if m == "headline" else "")
            rows.append({"seed": d["seed"], "model": name, "overlapped": f(q), "disjoint": f(p),
                         "Δ disjoint − overlapped [95% CI]": f"{delta:+.4f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"})
            if m == "headline":
                deltas.append(delta)
    out += ["## 1. Test macro-F1 [95% CI] and the paired difference", "",
            "The joint model is the same model in both settings, so its Δ is 0 by construction.", "", md(rows), ""]

    # 2. The class C view ---------------------------------------------------------------------
    rows = []
    for d, o in pairs:
        for r in (o, d):
            sp, h = r["test"]["specialists"], r["test"]["models"][r["headline"]]
            conf = np.array(h["confusion"])
            rows.append({"seed": r["seed"], "setting": r["setting"],
                         "A claims C rows": f"{sp['spec_a']['claim_rate']['C']:.3f}",
                         "B claims C rows": f"{sp['spec_b']['claim_rate']['C']:.3f}",
                         "headline merge": NAMES[r["headline"]].removeprefix("Merged: "),
                         "C precision": f"{h['per_class']['C']['precision']:.4f}",
                         "C recall": f"{h['per_class']['C']['recall']:.4f}", "C F1": f"{h['per_class']['C']['f1']:.4f}",
                         "true C → A": int(conf[c, 0]), "true C → B": int(conf[c, 1]), "true C → Other": int(conf[c, -1])})
    out += ["## 2. Class C: do A and B claim it?", "",
            "Claim = calibrated p ≥ 0.5 on the test rows of class C. In the overlapped setting A and B learned "
            "\"C is not mine\"; in the disjoint setting they never saw a C row.", "", md(rows), ""]

    # 3. Over the seeds -------------------------------------------------------------------------
    v = np.array(deltas)
    out += ["## 3. Headline merge, disjoint − overlapped, over the seeds", "",
            f"{len(v)} seed(s): " + ", ".join(f"{x:+.4f}" for x in v)
            + (f"; mean {v.mean():+.4f} ± {v.std(ddof=1):.4f} (SD)" if len(v) > 1 else "") + ".", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
