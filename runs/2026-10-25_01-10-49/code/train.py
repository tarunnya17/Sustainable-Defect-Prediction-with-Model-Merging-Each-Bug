"""Fine-tune one of the three pilot models from models/base/ with Hugging Face Trainer.

  --model spec_a   Specialist A: 3 labels, class A weighted up (loss weights [e, 1, 1])
  --model spec_b   Specialist B: 3 labels, class B weighted up (loss weights [1, e, 1])
  --model joint    Joint baseline: 3 labels, natural distribution (weights [1, 1, 1])

e = --emphasis (default 3). Weights are scaled so the mean weight per training row is 1,
which keeps the loss on the same scale for every model. Everything else is identical for the
three models: same training rows, same batch order (seed 42), same optimiser and schedule,
same validation rows, same early-stopping rule (validation macro-F1, patience 5).

The 3-class head saved in models/base/ is frozen in every model (only the encoder trains),
so after merging the encoders the same head fits all of them.

Test rows are never loaded here. Writes into the run folder:
  <run>/models/<model>/                 best-epoch weights + tokenizer
  <run>/results/<model>_train.json      settings, class weights, per-epoch history, best epoch
  <run>/results/<model>_val.parquet     validation probabilities (used by merge.py's checks)

Usage:  .venv/bin/python src/train.py --model spec_a --run-dir runs/<time> [--input edit|buggy] [--smoke]
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (AutoTokenizer, DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                          TrainingArguments)

from common import (BASE, CLASSES, MAX_LEN, MODELS, ROOT, SEED, EVAL_BATCH, head_state, load_model,
                    load_split, macro_f1, metrics, pick_gpu, predict_proba, set_seed, tokenized,
                    write_json)


def class_weights(model: str, emphasis: float, y: np.ndarray) -> np.ndarray:
    w = np.ones(len(CLASSES))
    if model == "spec_a":
        w[0] = emphasis
    elif model == "spec_b":
        w[1] = emphasis
    counts = np.bincount(y, minlength=len(CLASSES))
    return w * counts.sum() / (w * counts).sum()   # mean weight per training row = 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--input", choices=["edit", "buggy"], default="edit")
    ap.add_argument("--emphasis", type=float, default=3.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--smoke", action="store_true", help="tiny data and 2 epochs, for the end-to-end check")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    epochs = 2 if args.smoke else args.epochs

    pick_gpu()
    set_seed(SEED)
    t0 = time.time()
    train_df, val_df = load_split("train", args.input, args.smoke), load_split("val", args.input, args.smoke)
    weights = class_weights(args.model, args.emphasis, train_df.y.to_numpy())
    print(f"{args.model}: train {len(train_df)}  val {len(val_df)}  input {args.input}  "
          f"class weights {np.round(weights, 4).tolist()}")

    tok = AutoTokenizer.from_pretrained(BASE)
    train_ds, val_ds = tokenized(train_df, tok), tokenized(val_df, tok)
    model = load_model(BASE)
    head0 = head_state(model)
    model.classifier.requires_grad_(False)   # shared head stays exactly as in models/base
    w = torch.tensor(weights, dtype=torch.float)

    def weighted_ce(outputs, labels, num_items_in_batch=None):
        ce = F.cross_entropy(outputs.logits.float(), labels, reduction="none")
        return (w.to(ce.device)[labels] * ce).sum() / labels.numel()

    def compute_metrics(p):
        return {"macro_f1": macro_f1(p.label_ids, p.predictions.argmax(1))}

    ckpt = run / "checkpoints" / args.model
    targs = TrainingArguments(
        output_dir=str(ckpt), num_train_epochs=epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=EVAL_BATCH,
        weight_decay=args.weight_decay, warmup_steps=args.warmup, lr_scheduler_type="linear",
        max_grad_norm=1.0, bf16=True, seed=SEED, data_seed=SEED,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        save_total_limit=2, save_only_model=True, report_to="none", disable_tqdm=True,
        dataloader_num_workers=2)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tok), processing_class=tok,
                      compute_loss_func=weighted_ce, compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)])
    trainer.train()

    model = trainer.model
    assert all(torch.equal(v, head0[k]) for k, v in head_state(model).items()), "head changed"
    out = run / "models" / args.model
    trainer.save_model(str(out))
    shutil.rmtree(ckpt, ignore_errors=True)

    # Validation probabilities of the best epoch (merge.py compares against these).
    val_prob = predict_proba(model, val_ds, tok, run / "scratch")
    val_m = metrics(val_df.y.to_numpy(), val_prob)
    (run / "results").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y": val_df.y, **{f"p_{c}": val_prob[:, k] for k, c in enumerate(CLASSES)}}).to_parquet(
        run / "results" / f"{args.model}_val.parquet", index=False)

    logs = trainer.state.log_history
    history = [{"epoch": round(h["epoch"]), "step": h["step"], "train_loss": round(h["loss"], 4)}
               for h in logs if "loss" in h]
    for h in logs:
        if "eval_macro_f1" in h:
            next(e for e in history if e["step"] == h["step"])["val_macro_f1"] = round(h["eval_macro_f1"], 4)
    best_step = int(trainer.state.best_model_checkpoint.rsplit("-", 1)[1])
    result = {
        "model": args.model,
        "settings": vars(args) | {"run_dir": str(run.relative_to(ROOT)), "epochs_run": len(history),
                                  "seed": SEED, "base": str(BASE.relative_to(ROOT)), "max_len": MAX_LEN,
                                  "eval_batch": EVAL_BATCH, "head": "shared, frozen", "optimizer": targs.optim},
        "class_weights": dict(zip(CLASSES, np.round(weights, 4).tolist())),
        "rows": {"train": len(train_df), "val": len(val_df)},
        "history": history,
        "best_epoch": next(e["epoch"] for e in history if e["step"] == best_step),
        "best_val_macro_f1": round(trainer.state.best_metric, 4),
        "val": val_m,
        "minutes": round((time.time() - t0) / 60, 2),
    }
    write_json(run / "results" / f"{args.model}_train.json", result)
    print(f"  best epoch {result['best_epoch']}  val macro-F1 {result['best_val_macro_f1']}  "
          f"(recomputed {val_m['macro_f1']:.4f})  {result['minutes']} min")


if __name__ == "__main__":
    main()
