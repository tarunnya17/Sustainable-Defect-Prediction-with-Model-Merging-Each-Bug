"""Shared paths, labels, data loading, the specialists' training rows, inference, the rule that
turns K one-vs-rest scores into one (K+1)-class answer, metrics, and energy measurement.

K (environment variable, default 2) is the number of specialists:
  K=2  classes A, B, Other (the original design; every k = 2 result was made this way)
  K=3  classes A, B, C, Other with C = CHANGE_NUMERAL, models/base_k3 (the k = 3 runs, 2026-11-18)

Every script imports from here, so all models are loaded, scored and measured by the
same code. Libraries do the work: Hugging Face `datasets` (tokenising), `transformers`
(`Trainer` for training and inference), scikit-learn (row sampling, Platt scaling, metrics),
SciPy (bootstrap), CodeCarbon (energy), psutil and NVML (who else uses the machine).
"""
import dataclasses
import json
import os
import random
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
SIBLING = ROOT.parent / "merge-defect-pred"            # project the cleaned data comes from
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
# Deterministic cuBLAS (needed by torch.use_deterministic_algorithms). Transformers'
# full_determinism flag would also force CUDA_LAUNCH_BLOCKING=1, which only slows training down.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from scipy.special import expit, softmax  # noqa: E402
from scipy.stats import bootstrap  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,  # noqa: E402
                          DataCollatorWithPadding, Trainer, TrainingArguments)
from transformers.utils import logging  # noqa: E402

SEED = 42
SOURCE = SIBLING / "data" / "processed_large" / "all.parquet"   # 36,598 rows, 13 bug types
DATA = ROOT / "data" / "pilot.parquet"                          # + 3-class label `y` and `split`
BASE_K2 = ROOT / "models" / "base"                              # shared starting checkpoint, 3-output head
BASE_K3 = ROOT / "models" / "base_k3"                           # the same, head extended to 4 outputs
CODEBERT_CACHE = SIBLING / ".cache" / "huggingface" / "hub"     # holds microsoft/codebert-base

CLASS_A = "DIFFERENT_METHOD_SAME_ARGS"
CLASS_B = "CHANGE_IDENTIFIER"
CLASS_C = "CHANGE_NUMERAL"                    # the third class (k = 3; user, 2026-11-18)
K = int(os.environ.get("K", 2))
assert K in (2, 3), f"K={K}: only 2 or 3 specialists are implemented"
OWN_TYPES = [CLASS_A, CLASS_B, CLASS_C][:K]   # bug type of each specialist's own class
CLASSES = ["A", "B", "C"][:K] + ["Other"]     # label ids 0 .. K
BASE = BASE_K3 if K == 3 else BASE_K2
TEXT = {"edit": "text_edit", "buggy": "text"}  # --input -> data column
MAX_LEN = 256
EVAL_BATCH = 256
OWN = {f"spec_{c.lower()}": k for k, c in enumerate(CLASSES[:-1])}   # own class = own head output
MODELS = list(OWN) + ["joint"]
MERGED = ["merged_avg", "merged_ta", "merged_ties", "merged_dare_ties"]
LOC =["projectName", "fixCommitSHA1", "bugFilePath", "bugLineNum", "bugNodeStartChar"]
N_BOOT = 1000                                  # bootstrap resamples of the test rows

logging.set_verbosity_error()


def set_seed(seed: int = SEED) -> None:
    """Seeds plus deterministic GPU kernels: a rerun gives bit-identical models."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def pick_gpu(min_free: int = 20000) -> None:
    """Shared lab machine: use ONE GPU, the one with the most free memory (then the lowest load),
    unless one is set already. Refuses if it has less than min_free MiB free."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    gpu, free, _ = min((tuple(map(int, line.split(","))) for line in out.strip().splitlines()),
                       key=lambda t: (-t[1], t[2]))
    if free < min_free:
        raise SystemExit(f"No GPU with {min_free} MiB free (best: GPU {gpu}, {free} MiB free).")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def class_ids(label: pd.Series) -> np.ndarray:
    """Bug type -> label id for the current K: own types 0 .. K-1, everything else K (Other)."""
    return label.map({t: k for k, t in enumerate(OWN_TYPES)}).fillna(K).astype(int).to_numpy()


def load_split(split: str, input: str = "edit", smoke: bool = False) -> pd.DataFrame:
    """Rows of one split ("train", "val" or "test") with the model input in `text` and the label id
    in `y` (for the current K). Only evaluate.py asks for "test". The smoke sample is drawn on the
    stored 3-class label, so k = 2 and k = 3 smoke runs use the same rows."""
    df = pd.read_parquet(DATA)
    df = df[df.split == split].reset_index(drop=True)
    if smoke:  # tiny stratified sample for the end-to-end check
        df = df.groupby("y", group_keys=False).sample(frac=1, random_state=SEED).groupby("y").head(
            {"train": 200, "val": 100, "test": 100}[split]).reset_index(drop=True)
    return df.assign(text=df[TEXT[input]], y=class_ids(df.label))


def ovr_rows(df: pd.DataFrame, model: str, neg_ratio: float = 1.0, seed: int = SEED,
             exclude: list[str] | None = None) -> pd.DataFrame:
    """Training rows of one model. joint: all rows. A specialist: every row of its own class ("mine")
    plus round(neg_ratio x that many) other rows ("not mine"), drawn with a seeded split stratified by
    bug type. Without such rows a specialist learns "everything is mine" (sibling project, step 9;
    FedOV, Diao et al., ICLR 2023). The negatives' real types are never used in training: the loss
    only sees y == own class. Rows keep their file order.
    exclude: bug types a specialist must never see (the disjoint setting; reports/k3_settings_rationale.md).
    The usual "not mine" rows are drawn first, then the excluded types' rows among them are swapped for
    as many other unused rows (seeded, stratified by bug type). So the disjoint rows differ from the
    usual ones only in those swapped rows, and the number of "not mine" rows stays the same."""
    if model == "joint":
        return df
    own = OWN[model]
    pos, pool = df.index[df.y == own], df[df.y != own]
    n_neg = round(neg_ratio * len(pos))
    assert 0 < n_neg < len(pool), f"--neg-ratio {neg_ratio} asks for {n_neg} of {len(pool)} other rows"
    neg, _ = train_test_split(pool.index, train_size=n_neg, random_state=seed, stratify=pool.label)
    if exclude:
        drop = neg[pool.loc[neg].label.isin(exclude)]
        rest = pool.drop(neg)
        rest = rest[~rest.label.isin(exclude)]
        if len(drop):
            strat = rest.label if rest.label.value_counts().min() >= 2 else None   # tiny smoke pools
            swap, _ = train_test_split(rest.index, train_size=len(drop), random_state=seed, stratify=strat)
            neg = neg.difference(drop).union(swap)
    rows = df.loc[pos.union(neg)].reset_index(drop=True)
    assert (rows.y == own).sum() == len(pos) and len(rows) == len(pos) + n_neg
    assert not exclude or not rows.label.isin(exclude).any()
    return rows


def tokenized(df: pd.DataFrame, tok) -> Dataset:
    ds = Dataset.from_pandas(df[["text", "y"]].rename(columns={"y": "labels"}), preserve_index=False)
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN),
                  batched=True, remove_columns=["text"])


def eval_args(out_dir: Path) -> TrainingArguments:
    """Inference settings shared by every model (same batching, same bf16 autocast)."""
    return TrainingArguments(output_dir=str(out_dir), per_device_eval_batch_size=EVAL_BATCH, bf16=True,
                             report_to="none", disable_tqdm=True, dataloader_num_workers=2, seed=SEED)


def predict_logits(model, ds: Dataset, tok, scratch: Path) -> np.ndarray:
    """Raw head outputs (rows x (K+1)) of a model on a tokenised dataset."""
    trainer = Trainer(model=model, args=eval_args(scratch), data_collator=DataCollatorWithPadding(tok),
                      processing_class=tok)
    return trainer.predict(ds).predictions.astype(np.float64)


def predict_proba(model, ds: Dataset, tok, scratch: Path) -> np.ndarray:
    """Class probabilities (rows x (K+1), softmax) of a model on a tokenised dataset."""
    return softmax(predict_logits(model, ds, tok, scratch), axis=1)


def fit_platt(z: np.ndarray, is_class: np.ndarray) -> list[float]:
    """Platt scaling: [coef, intercept] of a logistic regression of "is this class" on one logit,
    fitted on validation rows. It also undoes the specialists' 1:1 training balance."""
    lr = LogisticRegression().fit(z.reshape(-1, 1), is_class.astype(int))
    return [float(lr.coef_[0, 0]), float(lr.intercept_[0])]


def platt(z: np.ndarray, params: list[float] | None) -> np.ndarray:
    """P(is this class) from a logit; params None = plain sigmoid (no calibration)."""
    return expit(z if params is None else params[0] * z + params[1])


def combine_ovr(zs: list[np.ndarray], platts: list | None = None) -> np.ndarray:
    """K one-vs-rest scores -> (K+1)-class probabilities: p_1 .. p_K and p_Other = (1 - p_1)...(1 - p_K)
    ("no specialist claims it"), normalised to sum to 1. argmax = prediction. platts: one Platt
    calibration per score (None = plain sigmoid)."""
    ps = [platt(z, c) for z, c in zip(zs, platts or [None] * len(zs))]
    other = 1 - ps[0]
    for p in ps[1:]:
        other = other * (1 - p)
    p = np.stack(ps + [other], axis=1)
    return p / p.sum(axis=1, keepdims=True)


def specialist_metrics(z: np.ndarray, y: np.ndarray, own: int, params: list[float]) -> dict:
    """One specialist as a binary detector of its own class: AUC of its logit, precision / recall / F1
    at calibrated p >= 0.5, and the share of each true class's rows it claims (calibrated p >= 0.5).
    On other classes' rows that share should be near 0; "everything is mine" shows as 1."""
    claims = platt(z, params) >= 0.5
    p, r, f, _ = precision_recall_fscore_support(y == own, claims, average="binary", zero_division=0)
    return {"auc": float(roc_auc_score(y == own, z)), "precision": float(p), "recall": float(r), "f1": float(f),
            "claim_rate": {c: float(claims[y == k].mean()) for k, c in enumerate(CLASSES)}}


def load_model(path: Path):
    return AutoModelForSequenceClassification.from_pretrained(path, num_labels=len(CLASSES))


def head_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.classifier.state_dict().items()}


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0))


def metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    """Accuracy, per-class and macro precision / recall / F1, one-vs-rest AUC, confusion matrix."""
    pred, labels = prob.argmax(1), list(range(len(CLASSES)))
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    auc = [float(roc_auc_score(y == k, prob[:, k])) for k in labels]
    per_class = {c: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                     "auc": auc[k], "support": int(support[k])} for k, c in enumerate(CLASSES)}
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
            "macro_f1": float(f.mean()), "macro_auc": float(np.mean(auc)),
            "per_class": per_class,
            "confusion": confusion_matrix(y, pred, labels=labels).tolist()}


def macro_auc(y, prob) -> float:
    return float(np.mean([roc_auc_score(y == k, prob[:, k]) for k in range(len(CLASSES))]))


def bootstrap_ci(stat, n: int) -> list[float]:
    """Percentile 95% CI of stat(row indices) over bootstrap resamples of n test rows. Every call
    uses the same seed, so all models see the same resamples (paired comparisons)."""
    res = bootstrap((np.arange(n),), stat, n_resamples=N_BOOT, vectorized=False, method="percentile",
                    random_state=np.random.default_rng(SEED))
    return [round(float(res.confidence_interval.low), 4), round(float(res.confidence_interval.high), 4)]


def headline_merge(run: Path) -> str:
    """The merged model with the best validation macro-F1 (ties: the first in MERGED). The write-up
    headlines this one, so no merge is picked on test."""
    score = {m: json.loads(p.read_text())["best_val_macro_f1"] for m in MERGED
             if (p := run / "results" / f"{m}_select.json").exists()}
    return max(score, key=score.get)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


# Energy (CodeCarbon) ------------------------------------------------------------------------------
# Every script cuts its work into blocks that follow each other without gaps (e.g. train.py: setup,
# train, finish). Each block is one CodeCarbon task and one row of <run>/results/energy.csv, so a
# stage's energy is the sum of its rows. Only the task API is used: in CodeCarbon 3.3.2 a task inside
# start() / stop() resets the tracker's start time, so a stage total measured around tasks would be wrong
# (tested 2026-11-05: an 11 s stage with a 3 s task was reported as 7 s).

WORK = ["rows", "epochs", "steps", "flos", "merges", "rep", "loops", "predictions", "passes"]  # units of work


def energy_tracker(stage: str):
    """One CodeCarbon tracker per script: whole machine (CodeCarbon always measures the whole GPU), location
    set by hand (no IP lookup), PUE 1 (IT energy only), no CSV of its own (measured() writes energy.csv)."""
    from codecarbon import OfflineEmissionsTracker
    return OfflineEmissionsTracker(project_name="each-bug-class-predictor-merge", experiment_name=stage,
                                   country_iso_code=os.environ.get("CC_COUNTRY", "CAN"),
                                   region=os.environ.get("CC_REGION", "saskatchewan"),
                                   tracking_mode="machine", pue=1.0, output_methods=[], log_level="warning")


def gpu_indices() -> list[int]:
    """NVML indices of the GPUs this run uses (CUDA_VISIBLE_DEVICES; run_pilot.sh sets
    CUDA_DEVICE_ORDER=PCI_BUS_ID so that CUDA's numbering is NVML's)."""
    import pynvml
    pynvml.nvmlInit()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    return [int(i) for i in vis.split(",")] if vis else list(range(pynvml.nvmlDeviceGetCount()))


def foreign_gpu_procs() -> int:
    """Number of processes on our GPU(s) that are neither this process nor one of its children."""
    import pynvml
    me = psutil.Process()
    own = {me.pid} | {c.pid for c in me.children(recursive=True)}
    pids = set()
    for i in gpu_indices():
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h) + pynvml.nvmlDeviceGetGraphicsRunningProcesses(h)
        pids |= {p.pid for p in procs}
    return len(pids - own)


def cpu_seconds() -> tuple[float, float]:
    """(busy CPU seconds of the whole machine, CPU seconds of this process and its children).
    Guest time (virtual machines) is already part of user time on Linux, so it is not added twice."""
    t = psutil.cpu_times()
    busy = t.user + t.nice + t.system + t.irq + t.softirq + t.steal
    me = psutil.Process()
    c = me.cpu_times()
    own = c.user + c.system + c.children_user + c.children_system     # children_*: children that have ended
    for child in me.children(recursive=True):                          # children still running
        try:
            ct = child.cpu_times()
            own += ct.user + ct.system
        except psutil.NoSuchProcess:
            pass
    return busy, own


@contextmanager
def measured(tracker, run: Path, stage: str, task: str, seed: int = SEED, **work):
    """Measure one block of work as a CodeCarbon task and append one row to <run>/results/energy.csv.
    The row has the labels, all of CodeCarbon's numbers for the block (duration s; cpu / gpu / ram / total
    energy kWh; mean power W; emissions kg), the units of work (WORK; the block can add some to the
    yielded dict) and two numbers that show whether someone else used the machine meanwhile:
      foreign_gpu_procs   most processes of others seen on our GPU (checked every 5 s)
      foreign_cpu_cores   CPU cores used on average by everything except this process and its children."""
    most, done = [foreign_gpu_procs()], threading.Event()

    def watch():
        while not done.wait(5):
            most[0] = max(most[0], foreign_gpu_procs())

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    busy0, own0 = cpu_seconds()
    tracker.start_task(f"{stage}:{task}")
    try:
        yield work
    finally:
        d = tracker.stop_task()
        busy1, own1 = cpu_seconds()
        done.set()
        watcher.join()
    row = {"stage": stage, "task": task, "seed": seed, "pid": os.getpid(), **dataclasses.asdict(d),
           **{k: work.get(k) for k in WORK},
           "foreign_gpu_procs": max(most[0], foreign_gpu_procs()),
           "foreign_cpu_cores": round(((busy1 - busy0) - (own1 - own0)) / d.duration, 3)}
    path = run / "results" / "energy.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def energy_rows(run: Path, name: str = "energy.csv") -> pd.DataFrame:
    """energy.csv (or wall.csv) of a run, keeping for every stage only the rows of its latest attempt:
    a run resumed with FROM=... repeats stages, and their first attempt must not be counted twice."""
    e = pd.read_csv(run / "results" / name)
    return e[e.pid == e.stage.map(e.groupby("stage").pid.last())].reset_index(drop=True)


def log_wall(run: Path, stage: str, seed: int = SEED) -> None:
    """Append the script's wall time since the process started to <run>/results/wall.csv. Comparing it with
    the sum of the stage's measured blocks (check E2) shows how much the blocks miss (imports, start-up).
    `pid` (also in energy.csv) tells a rerun of a stage (run_pilot.sh FROM=...) from the first attempt."""
    path = run / "results" / "wall.csv"
    wall = time.time() - psutil.Process().create_time()
    pd.DataFrame([{"stage": stage, "seed": seed, "pid": os.getpid(), "wall_s": round(wall, 2)}]).to_csv(
        path, mode="a", header=not path.exists(), index=False)
