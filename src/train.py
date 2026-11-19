"""Fine-tune one model from models/base/ (K=3: models/base_k3/) with Hugging Face Trainer.

  --model spec_a   Specialist A, one-vs-rest: "is this bug DIFFERENT_METHOD_SAME_ARGS?"
  --model spec_b   Specialist B, one-vs-rest: "is this bug CHANGE_IDENTIFIER?"
  --model spec_c   Specialist C (K=3 only), one-vs-rest: "is this bug CHANGE_NUMERAL?"
  --model joint    Joint baseline: all training rows, K+1 labels (A, B[, C], Other)

A specialist trains on every row of its own class ("mine") plus --neg-ratio x that many other
rows ("not mine"), drawn by common.ovr_rows (seeded, stratified by bug type). Their real types
are never used: the loss is binary cross-entropy on the specialist's OWN head output only
(A: output 0, B: output 1), so each specialist only learns to recognise its own class. Without
the "not mine" rows a specialist learns "everything is mine" (sibling project, step 9).
Specialists stop early on their own-class validation AUC; afterwards a Platt calibration of
their own output is fitted on validation (common.fit_platt), used for the specialist metrics and G2.

The joint model is trained exactly as before: the model's own 3-class cross-entropy on all rows,
early stopping on validation macro-F1. Everything else is identical for the three models: same
optimiser and schedule, batch order from the seed, same validation rows, patience 5.

--seed (default 42) sets the training seed (batch order, dropout) and the "not mine" draw. The
split and the base head do not depend on it.

k = 3 (K=3; reports/k3_settings_rationale.md):
  --disjoint     (spec_a, spec_b) the disjoint setting: no CHANGE_NUMERAL (C) row at all, neither among
                 the "not mine" rows (the usual draw with its C rows swapped for as many rows of other
                 types; common.ovr_rows) nor in the validation rows used for early stopping. Afterwards Platt and the claim rates are refitted on the full
                 validation set (step 2: C exists by then); the C-free fit is kept as `platt_step1`.
  --adopt <run>  take the model from <run> instead of training it (the overlapped setting reuses the
                 k = 2 Specialists A and B; the disjoint setting reuses Specialist C and the joint model
                 of the overlapped run). The encoder is loaded into a models/base_k3 model, the head is
                 checked, the validation logits are recomputed and compared with the source's, and
                 Platt is refitted. Energy stage "adopt_<model>" (not part of any route).

The 3-output head saved in models/base/ is frozen in every model (only the encoder trains),
so after merging the encoders the same head fits all of them.

Energy: three CodeCarbon blocks, one after the other (common.measured): setup (data, tokenising,
model), train (trainer.train(); with rows, epochs, steps and FLOPs), finish (save, validation
logits, calibration). Stage name = the model name.

Test rows are never loaded here. Writes into the run folder:
  <run>/models/<model>/                 best-epoch weights + tokenizer
  <run>/results/<model>_train.json      settings, training rows per class, history, best epoch,
                                        validation metrics (specialists: + Platt parameters, claim rates)
  <run>/results/<model>_val.parquet     validation logits (used by merge.py's checks)
  <run>/results/energy.csv, wall.csv    energy rows of the three blocks, the script's wall time

Usage:  .venv/bin/python src/train.py --model spec_a --run-dir runs/<time> [--neg-ratio 1] [--seed 42]
                                      [--input edit|buggy] [--smoke] [--disjoint | --adopt runs/<source>]
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from transformers import (AutoTokenizer, DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                          TrainingArguments)

from common import (BASE, CLASS_C, CLASSES, K, MAX_LEN, MODELS, OWN, ROOT, SEED, EVAL_BATCH, energy_tracker,
                    fit_platt, head_state, load_model, load_split, log_wall, macro_f1, measured, metrics, ovr_rows,
                    pick_gpu, predict_logits, set_seed, specialist_metrics, tokenized, write_json)

ADOPT_MAX_LOGIT_DIFF = 0.1   # bf16 inference; a head that did not fit would differ by whole units


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--neg-ratio", type=float, default=1.0,
                    help="'not mine' rows per own-class row (specialists only; joint ignores it)")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed and 'not mine' draw")
    ap.add_argument("--input", choices=["edit", "buggy"], default="edit")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--smoke", action="store_true", help="tiny data and 2 epochs, for the end-to-end check")
    ap.add_argument("--disjoint", action="store_true", help="K=3, spec_a / spec_b: never see a C row")
    ap.add_argument("--adopt", type=Path, help="take the model from this run instead of training it")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    if args.adopt:
        return adopt(args, run)
    assert not args.disjoint or (K == 3 and args.model in ("spec_a", "spec_b")), "--disjoint: K=3, spec_a or spec_b"
    epochs = 2 if args.smoke else args.epochs
    own = OWN.get(args.model)                     # None for the joint model
    metric = "macro_f1" if own is None else "own_auc"

    pick_gpu()
    set_seed(args.seed)
    tracker = energy_tracker(args.model)
    t0 = time.time()

    with measured(tracker, run, args.model, "setup", args.seed):
        train_df = ovr_rows(load_split("train", args.input, args.smoke), args.model, args.neg_ratio, args.seed,
                            exclude=[CLASS_C] if args.disjoint else None)
        val_df = load_split("val", args.input, args.smoke)
        # Rows for early stopping: all validation rows, or (disjoint) those without a C row.
        stop_mask = (val_df.label != CLASS_C).to_numpy() if args.disjoint else np.ones(len(val_df), bool)
        train_rows = dict(zip(CLASSES, np.bincount(train_df.y, minlength=len(CLASSES)).tolist()))
        print(f"{args.model}: train {len(train_df)} {train_rows}  val {len(val_df)} (early stopping on "
              f"{stop_mask.sum()})  input {args.input}  seed {args.seed}  K {K}"
              + ("" if own is None else f"  own class {CLASSES[own]}  neg ratio {args.neg_ratio}")
              + ("  DISJOINT" if args.disjoint else ""))

        tok = AutoTokenizer.from_pretrained(BASE)
        train_ds, val_ds = tokenized(train_df, tok), tokenized(val_df, tok)
        stop_ds = tokenized(val_df[stop_mask].reset_index(drop=True), tok) if args.disjoint else val_ds
        model = load_model(BASE)
        head0 = head_state(model)
        model.classifier.requires_grad_(False)   # shared head stays exactly as in models/base

        def own_bce(outputs, labels, num_items_in_batch=None):
            """Specialist loss: is this row my class? Only the specialist's own output is trained."""
            return F.binary_cross_entropy_with_logits(outputs.logits[:, own].float(), (labels == own).float())

        def compute_metrics(p):
            if own is None:
                return {"macro_f1": macro_f1(p.label_ids, p.predictions.argmax(1))}
            return {"own_auc": float(roc_auc_score(p.label_ids == own, p.predictions[:, own]))}

        ckpt = run / "checkpoints" / args.model
        targs = TrainingArguments(
            output_dir=str(ckpt), num_train_epochs=epochs, learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=EVAL_BATCH,
            weight_decay=args.weight_decay, warmup_steps=args.warmup, lr_scheduler_type="linear",
            max_grad_norm=1.0, bf16=True, seed=args.seed, data_seed=args.seed,
            eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
            load_best_model_at_end=True, metric_for_best_model=metric, greater_is_better=True,
            save_total_limit=2, save_only_model=True, report_to="none", disable_tqdm=True,
            dataloader_num_workers=2)
        trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=stop_ds,
                          data_collator=DataCollatorWithPadding(tok), processing_class=tok,
                          compute_loss_func=None if own is None else own_bce, compute_metrics=compute_metrics,
                          callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)])

    with measured(tracker, run, args.model, "train", args.seed) as work:
        trainer.train()
        work.update(rows=len(train_df), epochs=round(trainer.state.epoch), steps=trainer.state.global_step,
                    flos=trainer.state.total_flos)

    with measured(tracker, run, args.model, "finish", args.seed):
        model = trainer.model
        assert all(torch.equal(v, head0[k]) for k, v in head_state(model).items()), "head changed"
        out = run / "models" / args.model
        trainer.save_model(str(out))
        shutil.rmtree(ckpt, ignore_errors=True)

        # Validation logits of the best epoch (merge.py compares against these).
        val_z = predict_logits(model, val_ds, tok, run / "scratch")
        y = val_df.y.to_numpy()
        (run / "results").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"y": y, **{f"z_{c}": val_z[:, k] for k, c in enumerate(CLASSES)}}).to_parquet(
            run / "results" / f"{args.model}_val.parquet", index=False)
        extra = {}
        if own is None:
            val_m = metrics(y, softmax(val_z, axis=1))
            recomputed = val_m["macro_f1"]
        else:
            extra["platt"] = fit_platt(val_z[:, own], y == own)
            val_m = specialist_metrics(val_z[:, own], y, own, extra["platt"])
            recomputed = float(roc_auc_score(y[stop_mask] == own, val_z[stop_mask, own]))
            if args.disjoint:
                extra["platt_step1"] = fit_platt(val_z[stop_mask, own], y[stop_mask] == own)
            if K == 3 and args.model != "spec_c":
                extra["c_rows_seen"] = {"train": int((train_df.label == CLASS_C).sum()),
                                        "early_stopping_val": int((val_df.label[stop_mask] == CLASS_C).sum())}

        logs = trainer.state.log_history
        history = [{"epoch": round(h["epoch"]), "step": h["step"], "train_loss": round(h["loss"], 4)}
                   for h in logs if "loss" in h]
        for h in logs:
            if f"eval_{metric}" in h:
                next(e for e in history if e["step"] == h["step"])[f"val_{metric}"] = round(h[f"eval_{metric}"], 4)
        best_step = int(trainer.state.best_model_checkpoint.rsplit("-", 1)[1])
        result = {
            "model": args.model,
            "settings": vars(args) | {"run_dir": str(run.relative_to(ROOT)), "epochs_run": len(history), "k": K,
                                      "setting": "disjoint" if args.disjoint else "overlapped",
                                      "base": str(BASE.relative_to(ROOT)), "max_len": MAX_LEN,
                                      "eval_batch": EVAL_BATCH, "head": "shared, frozen", "optimizer": targs.optim,
                                      "loss": "3-class cross-entropy" if own is None else f"binary CE on output {own}"},
            "own_class": None if own is None else CLASSES[own],
            "train_rows": train_rows,
            "rows": {"train": len(train_df), "val": len(val_df)},
            "history": history,
            "best_epoch": next(e["epoch"] for e in history if e["step"] == best_step),
            "val_metric": metric,
            "best_val": round(trainer.state.best_metric, 4),
            "val": val_m,
            **extra,
            "minutes": round((time.time() - t0) / 60, 2),
        }
        write_json(run / "results" / f"{args.model}_train.json", result)
    log_wall(run, args.model, args.seed)
    print(f"  best epoch {result['best_epoch']}  val {metric} {result['best_val']}  "
          f"(recomputed {recomputed:.4f})  {result['minutes']} min")
    if own is not None:
        print(f"  claims (calibrated p >= 0.5) per true class: {val_m['claim_rate']}")
    if "c_rows_seen" in extra:
        print(f"  C rows seen: {extra['c_rows_seen']}")


def adopt(args, run: Path) -> None:
    """Take <model> from another run (see the module docstring): same encoder, this run's base head."""
    src_run = args.adopt if args.adopt.is_absolute() else ROOT / args.adopt
    src = json.loads((src_run / "results" / f"{args.model}_train.json").read_text())
    s = src["settings"]
    src_k = s.get("k", 2)                         # runs made before k = 3 have no "k"
    assert K == 3, "--adopt is for the k = 3 runs"
    assert s["seed"] == args.seed, f"source seed {s['seed']} != --seed {args.seed}"
    assert s["input"] == args.input and s.get("smoke", False) == args.smoke, "source input / smoke differ"
    assert s.get("setting", "overlapped") == "overlapped", "only models trained in the overlapped way are reused"
    assert src_k == 3 or args.model in ("spec_a", "spec_b"), "from a k = 2 run only Specialists A and B fit"
    own = OWN.get(args.model)
    stage = f"adopt_{args.model}"
    pick_gpu()
    set_seed(args.seed)
    tracker = energy_tracker(stage)
    t0 = time.time()

    with measured(tracker, run, stage, "all", args.seed):
        tok = AutoTokenizer.from_pretrained(BASE)
        model = load_model(BASE)
        head0 = head_state(model)
        w = load_file(src_run / "models" / args.model / "model.safetensors")
        # The source head must be this run's base head (k = 2: its rows A, B, Other), so the encoder fits it.
        rows = list(range(len(CLASSES))) if src_k == 3 else [0, 1, 3]
        assert torch.equal(w["classifier.dense.weight"], head0["dense.weight"]), "source head dense differs"
        assert torch.equal(w["classifier.out_proj.weight"], head0["out_proj.weight"][rows]), "source out_proj differs"
        missing, unexpected = model.load_state_dict({k: v for k, v in w.items() if not k.startswith("classifier.")},
                                                    strict=False)
        assert not unexpected and all(k.startswith("classifier.") for k in missing), (missing, unexpected)
        assert all(torch.equal(v, head0[k]) for k, v in head_state(model).items()), "head changed"
        out = run / "models" / args.model
        model.save_pretrained(out)
        tok.save_pretrained(out)

        # Validation logits with this head, compared with the source's on the same rows.
        val_df = load_split("val", args.input, args.smoke)
        y = val_df.y.to_numpy()
        val_z = predict_logits(model, tokenized(val_df, tok), tok, run / "scratch")
        src_val = pd.read_parquet(src_run / "results" / f"{args.model}_val.parquet")
        cols = [CLASSES[own]] if own is not None else CLASSES
        assert len(src_val) == len(y)
        if own is not None:
            assert ((src_val.y == own) == (y == own)).all(), "source validation rows differ"
        else:
            assert (src_val.y == y).all(), "source validation rows differ"
        diff = max(float(np.abs(val_z[:, CLASSES.index(c)] - src_val[f"z_{c}"]).max()) for c in cols)
        same_sign = all(bool(((val_z[:, CLASSES.index(c)] > 0) == (src_val[f"z_{c}"] > 0)).all()) for c in cols)
        check = {"max_abs_logit_diff": diff, "same_sign_every_row": same_sign, "outputs": cols}
        assert diff < ADOPT_MAX_LOGIT_DIFF, check
        (run / "results").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"y": y, **{f"z_{c}": val_z[:, k] for k, c in enumerate(CLASSES)}}).to_parquet(
            run / "results" / f"{args.model}_val.parquet", index=False)

        extra = {}
        if own is None:
            val_m, train_rows = metrics(y, softmax(val_z, axis=1)), src["train_rows"]
        else:
            extra["platt"] = fit_platt(val_z[:, own], y == own)
            extra["platt_source"] = src.get("platt")
            val_m = specialist_metrics(val_z[:, own], y, own, extra["platt"])
            # The source's training rows under this run's labels (same rows: same positives, pool and draw).
            train_df = ovr_rows(load_split("train", args.input, args.smoke), args.model, s["neg_ratio"], args.seed)
            assert len(train_df) == sum(src["train_rows"].values()), "training rows differ from the source's"
            train_rows = dict(zip(CLASSES, np.bincount(train_df.y, minlength=len(CLASSES)).tolist()))
            if args.model != "spec_c":
                extra["c_rows_seen"] = {"train": int((train_df.label == CLASS_C).sum()),
                                        "early_stopping_val": int((val_df.label == CLASS_C).sum())}
        result = src | {"model": args.model, "train_rows": train_rows, "val": val_m, **extra,
                        "settings": s | {"k": K, "setting": "overlapped", "adopted_from": str(src_run.relative_to(ROOT)),
                                         "run_dir": str(run.relative_to(ROOT))},
                        "adopt_check": check, "adopt_minutes": round((time.time() - t0) / 60, 2)}
        write_json(run / "results" / f"{args.model}_train.json", result)
    log_wall(run, stage, args.seed)
    print(f"{args.model}: adopted from {src_run.relative_to(ROOT)}  check {check}"
          + ("" if own is None else f"  claims {val_m['claim_rate']}  C rows seen {extra.get('c_rows_seen', '–')}"))


if __name__ == "__main__":
    main()
