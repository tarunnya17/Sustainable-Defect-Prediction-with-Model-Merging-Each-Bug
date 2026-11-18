"""Stage 7 (BENCH=1; run once, on the seed-42 run): energy per prediction of each model.

Rows: the validation rows (energy does not depend on labels, and only evaluate.py reads test rows).
Configurations, each predicting every validation row the way evaluate.py does:
  joint      the joint model: one forward pass, softmax
  merge      the headline merge (common.headline_merge): one forward pass, Platt + combine_ovr
  idle       sleep, the machine's baseline power in between
(The ensemble and TF-IDF configurations were removed on 2026-11-18, user decision.)
Procedure: models are loaded and the rows tokenised before anything is measured. One warm-up pass per
configuration, which also times it; a measurement then loops over the rows `loops` times, enough to
last at least --min-secs (NVML's power readings are coarse on short blocks; Yang et al.). --reps
repetitions of every configuration, in an order shuffled with seed 42. Every measurement is one row
of energy.csv: stage "bench", task = configuration, with rep, loops, predictions and passes.

Usage:  .venv/bin/python src/energy_bench.py --run-dir runs/<time> [--reps 10] [--min-secs 60] [--smoke]
"""
import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

from scipy.special import softmax
from transformers import AutoTokenizer

from common import (BASE, CLASSES, OWN, ROOT, SEED, combine_ovr, energy_tracker, headline_merge, load_model, load_split,
                    log_wall, measured, pick_gpu, predict_logits, set_seed, tokenized)

CONFIGS = ["joint", "merge", "idle"]
PASSES = {"joint": 1, "merge": 1, "idle": 0}   # GPU forward passes per row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--min-secs", type=float, default=60)
    ap.add_argument("--smoke", action="store_true", help="2 repetitions of at least 5 s")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    reps, min_secs = (2, 5) if args.smoke else (args.reps, args.min_secs)
    res = lambda name: json.loads((run / "results" / name).read_text())
    settings = res("spec_a_train.json")["settings"]
    pick_gpu()
    set_seed(SEED)

    # Not measured: data, models.
    val = load_split("val", settings["input"], args.smoke)
    tok = AutoTokenizer.from_pretrained(BASE)
    val_ds, n = tokenized(val, tok), len(val)
    headline = headline_merge(run)
    models = {m: load_model(run / "models" / m) for m in ["joint", headline]}
    cal = {"merge": res(f"{headline}_select.json")["platt"]}
    scratch = run / "scratch" / "bench"
    logits = lambda m: predict_logits(models[m], val_ds, tok, scratch)

    def once(config: str):
        """Predict every validation row once (class probabilities)."""
        if config == "joint":
            return softmax(logits("joint"), axis=1)
        z = logits(headline)
        return combine_ovr([z[:, k] for k in OWN.values()], [cal["merge"][CLASSES[k]] for k in OWN.values()])

    loops = {"idle": 0}
    for c in CONFIGS[:-1]:                       # warm-up pass, which also times one pass
        t = time.perf_counter()
        assert once(c).shape == (n, len(CLASSES))
        loops[c] = max(1, math.ceil(min_secs / (time.perf_counter() - t)))
    print(f"{n} validation rows, headline merge {headline}; passes per measurement: {loops}", flush=True)

    order = [(c, r) for r in range(reps) for c in CONFIGS]
    random.Random(SEED).shuffle(order)
    tracker = energy_tracker("bench")
    for c, r in order:
        with measured(tracker, run, "bench", c, settings["seed"], rep=r, loops=loops[c],
                      predictions=n * loops[c], passes=PASSES[c]):
            if c == "idle":
                time.sleep(min_secs)
            for _ in range(loops[c]):
                once(c)
        print(f"  {c} rep {r} done", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    log_wall(run, "bench", settings["seed"])


if __name__ == "__main__":
    main()
