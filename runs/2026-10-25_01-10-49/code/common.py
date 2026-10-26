"""Shared paths, labels, data loading, inference and metrics for the pilot.

Every script imports from here, so all models are loaded, scored and measured by the
same code. Libraries do the work: Hugging Face `datasets` (tokenising), `transformers`
(`Trainer` for training and inference), scikit-learn (metrics).
"""
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIBLING = ROOT.parent / "merge-defect-pred"            # project the cleaned data comes from
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
# Deterministic cuBLAS (needed by torch.use_deterministic_algorithms). Transformers'
# full_determinism flag would also force CUDA_LAUNCH_BLOCKING=1, which only slows training down.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from scipy.special import softmax  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support, roc_auc_score)
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,  # noqa: E402
                          DataCollatorWithPadding, Trainer, TrainingArguments)
from transformers.utils import logging  # noqa: E402

SEED = 42
SOURCE = SIBLING / "data" / "processed_large" / "all.parquet"   # 36,598 rows, 13 bug types
DATA = ROOT / "data" / "pilot.parquet"                          # + 3-class label `y` and `split`
BASE = ROOT / "models" / "base"                                 # shared starting checkpoint
CODEBERT_CACHE = SIBLING / ".cache" / "huggingface" / "hub"     # holds microsoft/codebert-base

CLASS_A = "DIFFERENT_METHOD_SAME_ARGS"
CLASS_B = "CHANGE_IDENTIFIER"
CLASSES = ["A", "B", "Other"]                 # label ids 0, 1, 2
TEXT = {"edit": "text_edit", "buggy": "text"}  # --input -> data column
MAX_LEN = 256
EVAL_BATCH = 256
MODELS = ["spec_a", "spec_b", "joint"]
LOC = ["projectName", "fixCommitSHA1", "bugFilePath", "bugLineNum", "bugNodeStartChar"]

logging.set_verbosity_error()


def set_seed(seed: int = SEED) -> None:
    """Seeds plus deterministic GPU kernels: a rerun gives bit-identical models."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def pick_gpu() -> None:
    """Shared lab machine: use ONE GPU, the least busy one, unless one is set already."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    gpu, used = min((tuple(map(int, line.split(","))) for line in out.strip().splitlines()),
                    key=lambda t: t[1])
    if used > 1000:
        raise SystemExit(f"No free GPU (least used GPU {gpu} has {used} MiB in use).")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def load_split(split: str, input: str = "edit", smoke: bool = False) -> pd.DataFrame:
    """Rows of one split ("train", "val" or "test") with the model input in `text`.
    Only evaluate.py asks for "test"."""
    df = pd.read_parquet(DATA)
    df = df[df.split == split].reset_index(drop=True)
    if smoke:  # tiny stratified sample for the end-to-end check
        df = df.groupby("y", group_keys=False).sample(frac=1, random_state=SEED).groupby("y").head(
            {"train": 200, "val": 100, "test": 100}[split]).reset_index(drop=True)
    return df.assign(text=df[TEXT[input]])


def tokenized(df: pd.DataFrame, tok) -> Dataset:
    ds = Dataset.from_pandas(df[["text", "y"]].rename(columns={"y": "labels"}), preserve_index=False)
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN),
                  batched=True, remove_columns=["text"])


def eval_args(out_dir: Path) -> TrainingArguments:
    """Inference settings shared by every model (same batching, same bf16 autocast)."""
    return TrainingArguments(output_dir=str(out_dir), per_device_eval_batch_size=EVAL_BATCH, bf16=True,
                             report_to="none", disable_tqdm=True, dataloader_num_workers=2, seed=SEED)


def predict_proba(model, ds: Dataset, tok, scratch: Path) -> np.ndarray:
    """Class probabilities (rows x 3) of a model on a tokenised dataset."""
    trainer = Trainer(model=model, args=eval_args(scratch), data_collator=DataCollatorWithPadding(tok),
                      processing_class=tok)
    logits = trainer.predict(ds).predictions
    return softmax(logits.astype(np.float64), axis=1)


def load_model(path: Path):
    return AutoModelForSequenceClassification.from_pretrained(path, num_labels=len(CLASSES))


def head_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.classifier.state_dict().items()}


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))


def metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    """Accuracy, per-class and macro precision / recall / F1, one-vs-rest AUC, confusion matrix."""
    pred = prob.argmax(1)
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    auc = [float(roc_auc_score(y == k, prob[:, k])) for k in range(3)]
    per_class = {c: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                     "auc": auc[k], "support": int(support[k])} for k, c in enumerate(CLASSES)}
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
            "macro_f1": float(f.mean()), "macro_auc": float(np.mean(auc)),
            "per_class": per_class,
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
