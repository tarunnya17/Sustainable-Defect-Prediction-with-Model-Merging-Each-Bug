"""Merge the specialists (A and B; with K=3 also C) with mergekit, choosing each method's settings on validation.

The specialists come from train.py: one-vs-rest, each trained only to say whether a row is its own
class (A: head output 0, B: head output 1, C: head output 2). The merged model reads all own outputs
in one forward pass and turns them into one answer with common.combine_ovr: Platt-calibrated p_A, p_B
(, p_C) and p_Other = (1 - p_A)(1 - p_B)(...). The calibration is fitted on validation for every merge.

All merging is done by mergekit (`run_merge`, architecture RobertaForSequenceClassification).
Task vectors: tau_A = theta_A - theta_base, ... (theta_base = models/base, K=3: models/base_k3).

  avg        mergekit `linear`, weights 1/K each: plain weight average (k = 2: = TA with lambda 0.5)
  ta         mergekit `task_arithmetic`: base + lambda * (tau_A + tau_B [+ tau_C])
  ties       mergekit `ties`: per tensor keep the top `density` share of |tau| entries of each task
             vector, elect the sign of their sum, average the entries that agree (normalize: true),
             then base + lambda * that
  dare_ties  mergekit `dare_ties`: per tensor drop entries at random (keep share `density`), rescale
             the rest to the same L1 norm, then the same sign election and disjoint mean as TIES
             (normalize: true, so TIES and DARE-TIES differ only in how entries are dropped)

The head is frozen and identical in all specialists, so its task vector is 0 and every
method returns the base head unchanged (checked). That shared head is the merged model's head.

Per method, each grid point is merged into a scratch folder and scored on the validation rows:
Platt calibration of each own output fitted on those rows, then macro-F1 of
combine_ovr; ties go to the first grid point. The uncalibrated score (plain sigmoid) is recorded
too. The best setting is merged again into <run>/models/merged_<method>/ and must give the same
validation score (checks that DARE's random drop is reproducible with the fixed seed).
Test rows are never loaded here.

Checks before merging: each method applied to Specialist A alone (lambda 1, density 1) must
give back Specialist A: the same weights and the same sign of its own logit on every validation row.

The seed (DARE's random drop) is the specialists' training seed, read from spec_a_train.json.
Energy: CodeCarbon blocks one after the other (common.measured), stage "merge": setup (data,
task-vector statistics), checks, then per method grid_<method> (all grid merges and their
validation scores) and final_<method> (merge the chosen setting again, score it, write it).

Writes  <run>/models/merged_<method>/                 merged model (+ mergekit_config.yml)
        <run>/results/merged_<method>_select.json     grid, chosen setting, Platt parameters, validation metrics
        <run>/results/task_vectors.json               norms, pairwise cosines and sign conflicts of the task vectors
        <run>/results/energy.csv, wall.csv            energy rows of the blocks, the script's wall time

Usage:  .venv/bin/python src/merge.py --run-dir runs/<time> [--methods avg ta ties dare_ties] [--smoke]
"""
import argparse
import itertools
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from mergekit.config import MergeConfiguration
from mergekit.merge import run_merge
from mergekit.options import MergeOptions
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from common import (BASE, CLASSES, OWN, ROOT, combine_ovr, energy_tracker, fit_platt, head_state, load_model,
                    load_split, log_wall, macro_f1, measured, metrics, pick_gpu, predict_logits, set_seed, tokenized,
                    write_json)

TA_LAMBDAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TIES_DENSITIES = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
DARE_DENSITIES = [0.1, 0.3, 0.5, 0.7, 0.9]
TIES_LAMBDAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
GRIDS = {
    "avg": [{}],
    "ta": [{"lambda": l} for l in TA_LAMBDAS],
    "ties": [{"density": d, "lambda": l} for d, l in itertools.product(TIES_DENSITIES, TIES_LAMBDAS)],
    "dare_ties": [{"density": d, "lambda": l} for d, l in itertools.product(DARE_DENSITIES, TIES_LAMBDAS)],
}
SMOKE_GRIDS = {"avg": [{}], "ta": [{"lambda": 0.5}, {"lambda": 1.0}],
               "ties": [{"density": 0.5, "lambda": 1.0}], "dare_ties": [{"density": 0.5, "lambda": 1.0}]}
MERGEKIT = {"ta": "task_arithmetic", "ties": "ties", "dare_ties": "dare_ties"}
NORMALIZE = {"ta": False, "ties": True, "dare_ties": True}


def merge_config(method: str, params: dict, models: list[Path]) -> MergeConfiguration:
    """The mergekit configuration (same content as a mergekit YAML file)."""
    if method == "avg":
        cfg = {"merge_method": "linear", "dtype": "float32",
               "models": [{"model": str(m), "parameters": {"weight": 1 / len(models)}} for m in models]}
    else:
        model_params = {"weight": 1.0} | ({"density": params["density"]} if "density" in params else {})
        cfg = {"merge_method": MERGEKIT[method], "base_model": str(BASE), "dtype": "float32",
               "models": [{"model": str(m), "parameters": dict(model_params)} for m in models],
               "parameters": {"lambda": params["lambda"], "normalize": NORMALIZE[method]}}
    return MergeConfiguration.model_validate(cfg)


HEAD_TOL = 1e-6   # float32 round-off of the merge arithmetic on identical heads (e.g. weights 1/3)


def do_merge(cfg: MergeConfiguration, out: Path, seed: int) -> None:
    """Run mergekit, then put the base head back bit for bit. Every specialist has the same frozen head,
    so every method returns it up to float32 round-off (with 3 models, (h + h + h) / 3 need not be exactly
    h); the check allows HEAD_TOL and then restores the exact base head."""
    shutil.rmtree(out, ignore_errors=True)
    run_merge(cfg, str(out), MergeOptions(cuda=True, random_seed=seed, quiet=True, copy_tokenizer=True),
              config_source=cfg.to_yaml())
    w, base = load_file(out / "model.safetensors"), load_file(BASE / "model.safetensors")
    head = [k for k in base if k.startswith("classifier.")]
    diff = max(float((w[k] - base[k]).abs().max()) for k in head)
    assert diff <= HEAD_TOL, f"merged head differs from the base head by {diff}"
    if diff > 0:
        save_file(w | {k: base[k] for k in head}, str(out / "model.safetensors"), metadata={"format": "pt"})


def task_vector_stats(run: Path) -> dict:
    """Size and direction of the encoder task vectors (diagnostic, plain torch). Keys name the classes,
    e.g. cos_A_B, cos_A_joint, cos_A+B_joint, sign_conflict_share_A_B (k = 2 keys unchanged)."""
    base = load_file(BASE / "model.safetensors")
    keys = [k for k in base if k.startswith("roberta.") and base[k].is_floating_point()]
    tau = {}
    for m in list(OWN) + ["joint"]:
        w = load_file(run / "models" / m / "model.safetensors")
        tau[m] = torch.cat([(w[k] - base[k]).flatten().double() for k in keys])
    cos = lambda a, b: float(a @ b / (a.norm() * b.norm()))
    name = {m: CLASSES[k] for m, k in OWN.items()}
    out = {"encoder_tensors": len(keys), "encoder_params": int(tau["joint"].numel()),
           "norm": {m: float(t.norm()) for m, t in tau.items()}}
    for i, a in enumerate(OWN):
        for b in list(OWN)[i + 1:]:
            out[f"cos_{name[a]}_{name[b]}"] = cos(tau[a], tau[b])
    for a in OWN:
        out[f"cos_{name[a]}_joint"] = cos(tau[a], tau["joint"])
    out["cos_" + "+".join(name.values()) + "_joint"] = cos(sum(tau[m] for m in OWN), tau["joint"])
    for i, a in enumerate(OWN):
        for b in list(OWN)[i + 1:]:
            both = (tau[a] != 0) & (tau[b] != 0)
            out[f"sign_conflict_share_{name[a]}_{name[b]}"] = float(
                ((torch.sign(tau[a]) != torch.sign(tau[b])) & both).sum() / both.sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--methods", nargs="*", default=list(GRIDS), choices=list(GRIDS))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    settings = json.loads((run / "results" / "spec_a_train.json").read_text())["settings"]
    seed = settings["seed"]
    pick_gpu()
    set_seed(seed)
    tracker = energy_tracker("merge")
    grids = SMOKE_GRIDS if args.smoke else GRIDS

    with measured(tracker, run, "merge", "setup", seed):
        tok = AutoTokenizer.from_pretrained(BASE)
        val_df = load_split("val", settings["input"], args.smoke)
        val_ds, y = tokenized(val_df, tok), val_df.y.to_numpy()
        specs = [run / "models" / m for m in OWN]
        head0 = head_state(load_model(BASE))
        scratch = run / "scratch" / "merge"
        write_json(run / "results" / "task_vectors.json", task_vector_stats(run))

    def score(path: Path) -> np.ndarray:
        """Validation logits (rows x (K+1)) of a merged model."""
        model = load_model(path)
        assert all(torch.equal(v, head0[k]) for k, v in head_state(model).items()), f"{path}: head changed"
        return predict_logits(model, val_ds, tok, run / "scratch")

    own = list(OWN.values())                       # the own outputs: 0 (A), 1 (B)[, 2 (C)]

    def calibrated(z: np.ndarray) -> tuple[np.ndarray, dict]:
        """Class probabilities from the own outputs, each Platt-calibrated on these validation rows."""
        cal = {CLASSES[k]: fit_platt(z[:, k], y == k) for k in own}
        return combine_ovr([z[:, k] for k in own], list(cal.values())), cal

    # Check: each method on Specialist A alone gives back Specialist A. base + (theta_A - base) is not
    # always exactly theta_A in float32 (~1e-9 round-off), and bf16 inference can magnify that on a
    # borderline row, so the check is: same weights within 1e-6 and the same sign of Specialist A's
    # own logit (its "mine / not mine" call) on every validation row. The largest logit difference is
    # recorded for information.
    with measured(tracker, run, "merge", "checks", seed, merges=3):
        stored = pd.read_parquet(run / "results" / "spec_a_val.parquet")["z_A"].to_numpy()
        spec_a = load_file(specs[0] / "model.safetensors")
        checks = {}
        for method in ["ta", "ties", "dare_ties"]:
            do_merge(merge_config(method, {"lambda": 1.0, "density": 1.0} if method != "ta" else {"lambda": 1.0},
                                  specs[:1]), scratch, seed)
            merged = load_file(scratch / "model.safetensors")
            z = score(scratch)[:, 0]
            checks[method] = {
                "max_abs_weight_diff": max(float((merged[k] - v).abs().max()) for k, v in spec_a.items()
                                           if v.is_floating_point()),
                "same_predictions": bool(((z > 0) == (stored > 0)).all()),
                "max_abs_logit_diff": float(np.abs(z - stored).max())}
            assert checks[method]["max_abs_weight_diff"] < 1e-6 and checks[method]["same_predictions"], checks
        print("check, each method on spec_a alone:", checks)

    for method in args.methods:
        t0 = time.time()
        with measured(tracker, run, "merge", f"grid_{method}", seed, merges=len(grids[method])):
            grid = []
            for params in grids[method]:
                do_merge(merge_config(method, params, specs), scratch, seed)
                z = score(scratch)
                f1 = round(macro_f1(y, calibrated(z)[0].argmax(1)), 4)
                raw = round(macro_f1(y, combine_ovr([z[:, k] for k in own]).argmax(1)), 4)
                grid.append(params | {"val_macro_f1": f1, "val_macro_f1_raw": raw})
                print(f"  {method} {params}: val macro-F1 {f1} (uncalibrated {raw})", flush=True)
        with measured(tracker, run, "merge", f"final_{method}", seed, merges=1):
            best = max(grid, key=lambda r: r["val_macro_f1"])    # ties: first in grid order
            params = {k: v for k, v in best.items() if not k.startswith("val_")}
            cfg = merge_config(method, params, specs)
            out = run / "models" / f"merged_{method}"
            do_merge(cfg, out, seed)
            prob, cal = calibrated(score(out))
            val_m = metrics(y, prob)
            assert round(val_m["macro_f1"], 4) == best["val_macro_f1"], "re-merge gives a different model"
            write_json(run / "results" / f"merged_{method}_select.json", {
                "model": f"merged_{method}", "method": method, "mergekit_method": cfg.merge_method,
                "mergekit_config": yaml.safe_load(cfg.to_yaml()), "selected": params, "platt": cal,
                "best_val_macro_f1": best["val_macro_f1"], "best_val_macro_f1_raw": best["val_macro_f1_raw"],
                "val": val_m, "grid": grid,
                "sanity_check_spec_a_alone": checks, "seed": seed, "minutes": round((time.time() - t0) / 60, 2)})
            print(f"{method}: chose {params}  val macro-F1 {best['val_macro_f1']}  ({len(grid)} merges)")
    shutil.rmtree(scratch, ignore_errors=True)
    log_wall(run, "merge", seed)


if __name__ == "__main__":
    main()
