# each-bug-class-predictor-merge

Can two CodeBERT **specialists**, each trained mostly on one bug class, be **weight-merged** (task arithmetic, TIES, DARE-TIES) into a model that matches a **jointly trained** model? Data: ManySStuBs4J (full dataset, cleaned by the sibling project `../merge-defect-pred`).

Reports:
- `reports/label_skew_report.md`: current design (label-skewed split), key shares 50% / 80% / 95%; `reports/key_share_comparison.md`: the three runs on the same test rows.
- `reports/pilot_report.md`: first design (loss-weighted specialists), superseded; its code is in `runs/2026-10-25_01-10-49/code/`.
- Data counts: `reports/data_summary.md`.

## Design (decided by the user, 2026-10-25; don't reopen unless the user asks)

- **One 3-class task for every model:**

  | Label | Meaning |
  |---|---|
  | 0 = A | `DIFFERENT_METHOD_SAME_ARGS` |
  | 1 = B | `CHANGE_IDENTIFIER` |
  | 2 = Other | the other 11 bug types |

  The 3 declaration types were already dropped by the sibling's data cleaning.
- **Three models, same 3 labels, plain cross-entropy; the specialists differ only in their training rows.** This is the **label-skewed split** (user's choice, 2026-10-25), the standard design of RegMean (Jin et al., ICLR 2023) and Git Re-Basin §5.4 (Ainsworth et al., ICLR 2023):
  - Specialist A: `key_share` (80%) of the A rows, the rest of the B rows, half of Other.
  - Specialist B: `key_share` of the B rows, the rest of the A rows, the other half of Other.
  - Joint baseline: all training rows (= the two specialists' rows together).
  - Per-class seeded row split (`common.specialist_rows`, sklearn `train_test_split`); Other is stratified by bug type.
  - The control is `key_share` 0.5 (random halves, no specialisation).
  - It replaced the first design (same rows, loss weights ×3), which acted like a model soup.
- **Merge** the two specialists' encoders (TA, TIES, DARE-TIES) and use a compatible 3-class head.
- Evaluate the merged models, the specialists, the joint model and the **ensemble** (mean of the two specialists' probabilities) on the **same untouched test set**: accuracy, precision, recall, F1, AUC.
  - Headline merge = the method with the best **validation** macro-F1 (`common.headline_merge`).
- **Use existing libraries** for each task (user request):
  - mergekit for merging;
  - HF `Trainer` with `EarlyStoppingCallback` for training;
  - `datasets` for tokenising;
  - scikit-learn for splits, metrics and baselines;
  - `scipy.stats.bootstrap` for confidence intervals.

## Choices (each is a flag; documented in the report)

- **Input:** `text_edit` = buggy line with `<bug>` markers, ±3 context lines, and `<fix> fixed node </fix>`.
  - `--input buggy` / `INPUT=buggy` uses the buggy side only.
  - The sibling's step 7 showed that buggy-only input caps method-call classes near 0.47 macro-F1.
- **Key share:** `--key-share` / `KEY_SHARE` (default 0.8, allowed range [0.5, 1)). One run per share; runs are named `runs/<time>_k80`, `_k50`.
- **Head:** one 3-class head made once in `models/base/` (seed 42) and **frozen** in all models. Only the encoder trains, so the merged encoder fits that same head.
- **Split:**
  - test = source fold 0;
  - validation = the first of 10 `StratifiedGroupKFold` parts of the other folds that has no split group above 5% of the pool;
  - one seed (42).
- **Determinism:** `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`; reruns are bit-identical. Don't use transformers' `full_determinism=True`: it also forces `CUDA_LAUNCH_BLOCKING=1`, which is very slow.

## Where things are

| Path | What |
|---|---|
| `src/common.py` | Paths, labels, `load_split`, `specialist_rows` (label-skewed split), `tokenized`, `predict_proba` (Trainer), `metrics` (sklearn), `bootstrap_ci` (scipy), `headline_merge`, `pick_gpu` |
| `src/prepare_data.py` | `data/pilot.parquet`: 3-class `y` and the one `split` column every script uses |
| `src/make_base.py` | `models/base/`: CodeBERT + 8 marker tokens (ids 50265–50272), embedding resized once, 3-class head |
| `src/train.py` | `--model spec_a\|spec_b\|joint --key-share`: HF Trainer with the model's own CE loss, early stopping on val macro-F1 |
| `src/merge.py` | mergekit `run_merge`: `linear` (avg), `task_arithmetic`, `ties`, `dare_ties`; grid chosen on validation; sanity checks |
| `src/evaluate.py` | **Only script that reads the test rows.** All models + ensemble + majority + TF-IDF baselines, bootstrap CIs, paired Δ vs joint and vs ensemble |
| `src/report.py` | Markdown tables of one run → `<run>/summary.md` |
| `src/compare_runs.py` | Runs with different key shares on the same test rows (reads `test_probs.parquet`, not the data); asserts the joint models are identical → `reports/key_share_comparison.md` |
| `src/run_pilot.sh` | Whole pipeline on one free GPU; `KEY_SHARE=0.8\|0.5`; `SMOKE=1` tiny check; `RUN=… FROM=<1-6>` resumes |
| `runs/<time>_k<share>/` | One folder per run: `models/` (weights, large), `results/*.json`, `results/test_probs.parquet`, `logs/`, `summary.md` |

## Setup

- `.venv` lives entirely on the local `/u1` disk:
  - Python 3.11 is in `.cache/uv-python`, created with `uv` (`~/.local/bin/uv`).
  - Package versions are in `requirements.txt`; `UV_CACHE_DIR=.cache/uv`.
  - Long runs therefore don't need a Kerberos ticket.
- Rebuild the environment:
  ```
  UV_CACHE_DIR=.cache/uv UV_PYTHON_INSTALL_DIR=.cache/uv-python ~/.local/bin/uv python install 3.11
  ~/.local/bin/uv venv --python .cache/uv-python/cpython-3.11.16-linux-x86_64-gnu/bin/python3.11 .venv
  UV_CACHE_DIR=.cache/uv ~/.local/bin/uv pip install --python .venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
  UV_CACHE_DIR=.cache/uv ~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
  ```
- Don't install mergekit into the sibling's venv; it could change that project's torch/transformers versions.
- CodeBERT weights are read from `../merge-defect-pred/.cache/huggingface/hub`.

## Conventions

- Shared lab machine: use **one** free GPU and run jobs one after another (`run_pilot.sh` picks the least used GPU and refuses if it is busy). Check `nvidia-smi` first.
- Run detached: `setsid nohup bash src/run_pilot.sh > /dev/null 2>&1 &`. Both shares, one after the other: `setsid nohup bash -c 'KEY_SHARE=0.8 bash src/run_pilot.sh && KEY_SHARE=0.5 bash src/run_pilot.sh' > /dev/null 2>&1 &`.
- Stop a run with `kill -- -$(cat runs/<time>/pipeline.pid)`. The file holds the process group, so this also stops a chained launch.
- `SEED = 42`. Scripts run as `.venv/bin/python src/<script>.py` and use `ROOT = Path(__file__).resolve().parents[1]`.
- Test rows are read only by `evaluate.py`. Every choice (early stopping, merge λ / density) is made on validation.
- Keep code and explanations simple; the user is learning.

## Status

- [x] Environment, data, base checkpoint, pipeline; smoke run passes end to end
- [x] Full pilot run `runs/2026-10-25_01-10-49/` (~70 min), written up in `reports/pilot_report.md`.
  - Test macro-F1: joint 0.956, Specialist A 0.966, Specialist B 0.965, merged average 0.959, TA 0.967 (λ 0.6), TIES 0.969, DARE-TIES 0.971.
  - DARE-TIES beats joint by +0.015 [+0.011, +0.019] and the best specialist by +0.005 [+0.001, +0.009].
  - Caveat: both specialists learn the same task, so the merge acts like a model soup. Single seed.
  - The merge stage was rerun once (`FROM=4`): the first sanity check asserted on bf16 probability noise; it now checks weights and predicted classes.
- [x] User chose the label-skewed split (2026-10-25) after a literature check; it replaces the loss-weighted design (old `src/` snapshot in `runs/2026-10-25_01-10-49/code/`).
- [x] Smoke runs `runs/2026-10-25_14-09-35_k80_smoke/` and `runs/2026-10-25_14-19-25_k50_smoke/` pass end to end; `compare_runs.py` on them passes its checks (same test rows, identical joint models)
- [x] Full runs `runs/2026-10-25_14-31-52_k80/` (64 min) and `runs/2026-10-25_15-35-40_k50/` (73 min); comparison in `reports/key_share_comparison.md`; write-up in `reports/label_skew_report.md`. Test macro-F1:
  - joint 0.967 (identical in both runs)
  - 80%: specialists 0.934 / 0.949, ensemble 0.950, headline TIES 0.953 → vs joint −0.014 [−0.018, −0.010], vs ensemble +0.003 [−0.001, +0.007]
  - 50%: specialists 0.948 / 0.961, ensemble 0.961, headline DARE-TIES 0.968 → vs joint +0.001 [−0.003, +0.004]; TA / TIES 0.970
  - skew cost for the headline merge (80% − 50%): −0.015 [−0.019, −0.011]; the loss is mostly B → Other
  - caveats: single seed; the 50% specialists differ by 0.013 from each other; the 50% specialists and the joint model hit the 20-epoch limit; merges have lower AUC than joint (cause open)
- [x] 95% share (user's choice, 2026-10-26): `runs/2026-10-26_10-11-03_k95/` (65 min). Added to the comparison (run as `compare_runs.py --runs <k95> <k80> <k50>`, 50% last as the reference) and to the report.
  - Test macro-F1: specialists 0.879 / 0.934, ensemble 0.940, headline TIES 0.927.
  - Headline vs joint −0.040 [−0.046, −0.034]; vs ensemble −0.013 [−0.019, −0.007]; vs the better specialist −0.006 [−0.012, −0.000].
  - Plain average 0.884 (near Specialist A). Specialist A with 296 B rows: B recall 0.61.
  - cos(τ_A, τ_B): 0.40 / 0.21 / 0.13 at 50 / 80 / 95%.
- [ ] **Decide with the user** (report §7): 3 seeds per share (~10 h, or ~7 h for 80% + 95%); split by project; RegMean (not in mergekit; authors' code). Also possible: `INPUT=buggy`.
