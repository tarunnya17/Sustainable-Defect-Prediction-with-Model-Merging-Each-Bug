# each-bug-class-predictor-merge

Can two CodeBERT **specialists**, each trained only to recognise its own bug type, be **weight-merged** (task arithmetic, TIES, DARE-TIES) into one model that classifies the defect, and how close does it get to a **jointly trained** model? Data: ManySStuBs4J (full dataset, cleaned by the sibling project `../merge-defect-pred`).

**Branch `method/per-class-specialist`** (since 2026-10-28): one-vs-rest specialists. Branch `main` keeps the label-skewed design and its runs. **Branch `feat/sustainability-analysis`** (since 2026-11-03): energy measurement (CodeCarbon) on top of the one-vs-rest design.

Reports:
- `reports/ovr_specialists_report.md`: this branch's design (one-vs-rest specialists), written after its first full run.
- `reports/label_skew_report.md`: label-skewed design (on `main`), key shares 50% / 80% / 95%; `reports/key_share_comparison.md`: the three runs on the same test rows.
- `reports/pilot_report.md`: first design (loss-weighted specialists), superseded; its code is in `runs/2026-10-25_01-10-49/code/`.
- Data counts: `reports/data_summary.md`.
- `reports/research_decision_log.md` (2026-11-26): every research decision D1–D48 (alternatives, rationale, basis, impact) and the open issues, for the methodology section.
- k = 3 settings: `reports/k3_settings_rationale.md` (overlapped vs disjoint, literature, recommendation); results will go to `reports/k3_overlapped_vs_disjoint.md`.
- Energy measurement with CodeCarbon (measured 2026-11-05 on soarserver-5): `reports/energy_tables.md` (output of `energy_report.py` over the 3 seeds; write-up `reports/energy_report.md` still to do), `reports/energy_plan.md` (full plan, user decisions), `reports/energy_pipeline.md` (short version with diagrams).

## Design (decided by the user, 2026-10-28; don't reopen unless the user asks)

- **The final task has 3 classes:**

  | Label | Meaning |
  |---|---|
  | 0 = A | `DIFFERENT_METHOD_SAME_ARGS` |
  | 1 = B | `CHANGE_IDENTIFIER` |
  | 2 = Other | the other 11 bug types |

  The 3 declaration types were already dropped by the sibling's data cleaning.
- **One-vs-rest specialists** (user's choice, 2026-10-28, after a literature check). Each specialist only learns "is this bug my type?":
  - Specialist A: every A training row ("mine") plus as many other rows ("not mine"). Specialist B: the same for B.
  - The "not mine" rows are drawn by `common.ovr_rows` (sklearn `train_test_split`, stratified by bug type, seed 42). Their real types are never used in training.
  - Negatives may overlap between specialists, which is unavoidable once every type has a specialist.
  - **Why "not mine" rows:** without them a specialist learns "everything is mine". This happened in the sibling's step 9 (merged 0.43 vs joint 0.97). FedAwS (ICML 2020) and FedOV (ICLR 2023) report the same; the fix is FedOV's "unknown" class.
  - Loss: binary cross-entropy on the specialist's **own** head output only (A: output 0, B: output 1). Early stopping on own-class validation AUC.
  - **k = 2 only for now** (user, 2026-10-28). A third specialist, or all 13 types, comes later.
  - **k = 3 added (user, 2026-11-18):** class C = `CHANGE_NUMERAL` (labels 0 A, 1 B, 2 C, 3 Other = 10 types), `K=3` in the environment.
    - Head: `models/base_k3` = `models/base` with `out_proj` rows [A, B, new C, Other] (`make_base.py --k3`), so the k = 2 encoders of A and B fit it unchanged.
    - **Overlapped** (main): A and B are **reused** from the k = 2 run of the same seed (`train.py --adopt`); only C and a 4-class joint model are trained. The old A and B saw C rows as "not mine" (1,090 / 972); valid, see `reports/k3_settings_rationale.md`.
    - **Disjoint** (ablation): A and B retrained without any C row (`--disjoint`: the usual "not mine" draw with its C rows swapped for other rows; no C rows in early-stopping validation; Platt refitted on full validation). C and the joint model are copied from the overlapped run, so a pair differs only in A and B.
    - Both settings on seeds 42, 43, 44. Energy question: Specialist C + 3-way merge vs retraining the 4-class joint model (measured, replaces the projection).
- **Joint baseline:** all training rows, 3 labels, softmax cross-entropy. Unchanged from `main`, so it is bit-identical to the label-skew runs' joint model.
- **Merge** the two specialists' encoders (mergekit: average, TA, TIES, DARE-TIES). All models share the frozen 3-output head.
  - The merged model reads outputs 0 and 1 in one forward pass. `common.combine_ovr` turns them into 3 classes:
    - Platt-calibrate each output on validation (`common.fit_platt`, sklearn);
    - p_Other = (1 − p_A)(1 − p_B);
    - normalise; prediction = argmax.
  - Merge settings are chosen on validation macro-F1. Headline merge = the best on validation (`common.headline_merge`).
- **Evaluate** on the same untouched test set:
  - accuracy, precision, recall, F1 and AUC for the joint model and the merges (plus untuned CodeBERT as the floor), with paired Δ vs joint;
  - each specialist alone as a binary detector, including its claim rate on other classes' rows.
  - **No ensemble, TF-IDF or majority baseline** (user, 2026-11-18): removed from evaluation, report, benchmark and energy tables. Older runs and reports still contain them.
- **Checks fixed before the first full run** (in `src/report.py`):
  - G1: own-class validation AUC ≥ the joint model's − 0.01.
  - G2: each specialist claims ≤ 10% of every other class's validation rows.
  - (G3, headline merge ≥ ensemble − 0.02, was dropped with the ensemble on 2026-11-18; no replacement threshold.)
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
- **Negative ratio:** `--neg-ratio` / `NEG_RATIO` (default 1): "not mine" rows per own-class row. Runs are named `runs/<time>_ovr` (`_ovr_n2` for ratio 2).
- **Head:** one 3-output head made once in `models/base/` (seed 42) and **frozen** in all models. Only the encoder trains, so the merged encoder fits that same head. Specialists train only their own output; output 2 (Other) is trained only by the joint model.
- **Split:**
  - test = source fold 0;
  - validation = the first of 10 `StratifiedGroupKFold` parts of the other folds that has no split group above 5% of the pool;
  - one seed (42).
- **Determinism:** `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`; reruns are bit-identical. Don't use transformers' `full_determinism=True`: it also forces `CUDA_LAUNCH_BLOCKING=1`, which is very slow.

## Where things are

| Path | What |
|---|---|
| `src/common.py` | Paths, labels (`K` from the environment; `class_ids`), `load_split`, `ovr_rows` ("mine" + "not mine" rows; `seed`; `exclude` for disjoint), `tokenized`, `predict_logits` / `predict_proba` (Trainer), `fit_platt` + `combine_ovr` (K one-vs-rest scores → K+1 classes), `specialist_metrics`, `metrics` (sklearn), `bootstrap_ci` (scipy), `headline_merge`, `pick_gpu`; energy: `energy_tracker`, `measured` (one CodeCarbon task = one row of `energy.csv`, with foreign GPU processes and CPU use), `energy_rows`, `log_wall` |
| `src/prepare_data.py` | `data/pilot.parquet`: 3-class `y` and the one `split` column every script uses |
| `src/make_base.py` | `models/base/`: CodeBERT + 8 marker tokens (ids 50265–50272), embedding resized once, 3-class head; `--k3` → `models/base_k3/` (4-row `out_proj`) |
| `src/train.py` | `--model spec_a\|spec_b[\|spec_c]\|joint --neg-ratio --seed [--disjoint \| --adopt <run>]`: HF Trainer; energy blocks `setup`, `train`, `finish`; specialists: own-output BCE via `compute_loss_func`, early stopping on own-class AUC, Platt fitted on validation; joint: the model's own CE, early stopping on val macro-F1 |
| `src/merge.py` | mergekit `run_merge`: `linear` (avg), `task_arithmetic`, `ties`, `dare_ties`; grid chosen on calibrated validation macro-F1; sanity checks; seed from the specialists' settings; energy blocks `setup`, `checks`, `grid_<m>`, `final_<m>` |
| `src/evaluate.py` | **Only script that reads the test rows.** Untuned base, joint, merges; bootstrap CIs, paired Δ vs joint; specialists as binary detectors; uncalibrated merge scores |
| `src/report.py` | Markdown tables of one run → `<run>/summary.md`, with checks G1 and G2 and a per-stage energy table |
| `src/energy_check.py` | Stage 0: `machine.json` (hardware, measured vs estimated, versions, git commit, who else is on the machine) + 5-min idle power |
| `src/energy_bench.py` | Stage 7 (`BENCH=1`, seed-42 run): J per prediction of joint, headline merge, idle; validation rows; 10 shuffled repetitions ≥ 60 s |
| `src/energy_report.py` | `--runs <s42> <s43> <s44> [--k3-runs … --dis-runs …]`: the paper's energy tables (setup, stages, routes joint vs merge, inference, adding a class: projected, or measured with k = 3 runs, CO₂e) and checks E1–E3 (E3: merge ≈ joint per prediction) |
| `src/compare_runs.py` | Label-skew runs only (from `main`; reads `key_share`); not used on this branch |
| `src/compare_settings.py` | `K=3`, `--pairs <dis> <ovl> ...`: disjoint vs overlapped per seed (checks shared C and joint, 0 C rows seen), paired Δ, C claims |
| `src/run_pilot.sh` | Whole pipeline on one free GPU; stage 0 `energy_check` … 6 `report`, 7 `energy_bench` with `BENCH=1`; `SEED=42` (suffix `_s<seed>`, training order rotates); `NEG_RATIO=1`; `K=3 SOURCE_RUN=<k2 run>` (suffix `_k3`) and `K=3 DISJOINT=1 SOURCE_RUN=<k3 run>` (`_k3_dis`); `SMOKE=1` tiny check; `RUN=… FROM=<0-7>` resumes; refuses non-smoke runs with uncommitted code; `HOME=.cache/home` |
| `runs/<time>_ovr/` | One folder per run: `models/` (weights, large), `results/*.json`, `results/test_probs.parquet`, `results/energy.csv` + `wall.csv` + `machine.json`, `logs/`, `summary.md`. The `_k*` folders are label-skew runs from `main` |
| `requirements-lock.txt` | Exact versions of all 114 packages (`uv pip freeze` of soarserver-1); soarserver-5's venv is synced to it |

## Setup

- `.venv` lives entirely on the local `/u1` disk:
  - Python 3.11 is in `.cache/uv-python`, created with `uv` (`~/.local/bin/uv`).
  - Package versions: top-level pins in `requirements.txt`, every package in `requirements-lock.txt`; `UV_CACHE_DIR=.cache/uv`.
  - Long runs therefore don't need a Kerberos ticket.
- Rebuild the environment:
  ```
  UV_CACHE_DIR=.cache/uv UV_PYTHON_INSTALL_DIR=.cache/uv-python ~/.local/bin/uv python install 3.11.16
  ~/.local/bin/uv venv --python .cache/uv-python/cpython-3.11.16-linux-x86_64-gnu/bin/python3.11 .venv
  UV_CACHE_DIR=.cache/uv ~/.local/bin/uv pip install --python .venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
  UV_CACHE_DIR=.cache/uv ~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
  UV_CACHE_DIR=.cache/uv ~/.local/bin/uv pip sync --python .venv/bin/python requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
  ```
  The last line makes every package version identical on both servers (done on soarserver-5, 2026-11-05).
- Don't install mergekit into the sibling's venv; it could change that project's torch/transformers versions.
- CodeBERT weights are read from `../merge-defect-pred/.cache/huggingface/hub`.

## Conventions

- Shared lab machine: use **one** GPU and run jobs one after another. Check `nvidia-smi` first.
  - The GPUs are rarely idle, so **don't wait for an idle one** (user, 2026-10-28).
  - `run_pilot.sh` and `common.pick_gpu` take the GPU with the most free memory and refuse only below `MIN_FREE` = 20,000 MiB.
  - A run on a shared GPU is slower but gives the same results.
- Run detached: `setsid nohup bash src/run_pilot.sh > /dev/null 2>&1 &`. Several runs one after the other: `setsid nohup bash -c 'bash src/run_pilot.sh && NEG_RATIO=2 bash src/run_pilot.sh' > /dev/null 2>&1 &`.
- Stop a run with `kill -- -$(cat runs/<time>/pipeline.pid)`. The file holds the process group, so this also stops a chained launch.
- `SEED = 42` (default; `--seed` / `SEED=` for the energy runs). Scripts run as `.venv/bin/python src/<script>.py` and use `ROOT = Path(__file__).resolve().parents[1]`.
- **Energy runs (user, 2026-11-05):** code is written and tested on soarserver-1; measured runs go to **soarserver-5** (1 × L4, otherwise quiet).
  - Same path there: `/u1/users/scb052/Projects/each-bug-class-predictor-merge`, cloned from soarserver-1 (`git pull` there to update). Never edit code on soarserver-5.
  - Results come back with `rsync -a --exclude models/ soarserver-5:<repo>/runs/<run>/ runs/<run>/`, then are committed here.
  - During measured runs: no VS Code / Claude session there and no polling; launch detached over SSH and leave it alone. A short read-only check (`ssh`, `tail` a log, `exit`) is fine: it can't stop the run (own session, `nohup`) and adds only a fraction of a CPU-second.
  - `/student` is NFS with Kerberos (`sec=krb5p`, tickets 10 h). Runs don't need it (`HOME=.cache/home`), but SSH key login to soarserver-5 does: if it fails, ask the user to log in there or run `kinit -R`.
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
- Label-skew options still open on `main` (report §7): 3 seeds per share; split by project; RegMean; `INPUT=buggy`.

**Branch `method/per-class-specialist`:**
- [x] 2026-10-28: literature check. Sources: sibling step 9; FedAwS; FedOV; CWE-specific detectors (arXiv 2408.02329); ZipIt!; MagMax; Chitale et al. 2023; routing vs merging (arXiv 2603.03535).
  - User chose one-vs-rest specialists with a 1:1 "not mine" sample, k = 2.
  - Code changed in `common`, `train`, `merge`, `evaluate`, `report`, `run_pilot.sh`. CPU checks pass (row counts, combine rule).
- [x] Smoke run `runs/2026-10-28_13-56-18_ovr_smoke/` passes end to end (5 min).
  - Its scores mean nothing (2 epochs, 400 rows; weak specialists, so everything is predicted Other).
  - Its joint model's validation macro-F1 (0.4109) equals the label-skew smoke run's, as expected.
  - One report-column bug was fixed afterwards and its summary regenerated.
- [x] Full run `runs/2026-10-28_14-01-30_ovr/` (81 min, shared GPU 1), written up in `reports/ovr_specialists_report.md`.
  - The joint model is bit-identical to all three label-skew runs' (test 0.967).
  - G1 pass (own-class val AUC A 0.999, B 0.991). G2 pass (claims ≤ 4.6% of other types' val rows).
  - Test macro-F1: ensemble 0.930; headline TIES 0.909 (density 0.2, λ 2.0, at the grid edge); DARE-TIES 0.916; TA 0.908; average 0.814.
  - Headline vs joint −0.058 [−0.065, −0.051]; vs ensemble −0.020 [−0.028, −0.014] → **G3 FAIL**, borderline (threshold −0.02).
  - Merges lose by not claiming (B → Other 291, A → Other 92). The ensemble loses by over-claiming (Other → B 219; Specialist B test F1 0.863).
  - Calibration adds 0.03–0.15 to every merge, nothing to the ensemble. cos(τ_A, τ_B) = 0.07.
  - vs label-skew headline merges (same test rows): −0.058 (50%), −0.043 (80%), −0.018 (95%).
- [ ] **Decide with the user** (report §10): `NEG_RATIO=2`; wider TIES λ grid; k = 3; positive-unlabeled variant; 3 seeds.
- Later: a third specialist (k = 3); a positive-unlabeled variant (the "not mine" pool unlabeled, may contain own class); all 13 types.
- [x] 2026-11-03: energy plan drafted (`reports/energy_plan.md`). User decisions: measure training cost (joint vs merge route vs ensemble route), inference cost, and the cost of adding a class (projected until k = 3 exists); 3 seeds (42, 43, 44).
- [x] 2026-11-05: measured runs moved to **soarserver-5** (user); code written here, runs there. Decisions: CPU and RAM stay CodeCarbon estimates (RAPL and IPMI are root-only; no admin request); PUE 1 + one row × 1.56; other users: log, flag, rerun (E1); headline = total kWh with the split, plus GPU kWh alone (measured lower bound), after a literature check (total: Strubell 2019, Henderson 2020, Wang 2023, Luccioni 2024; GPU only: Dodge 2022, BLOOM 2023, ML.ENERGY 2025); defaults kept (Saskatchewan intensity + sensitivity rows, embodied excluded, what a seed changes, paper numbers from the 3 soarserver-5 runs).
  - Implemented (commits `8902e7b`, `1aa9276`); CodeCarbon 3.3.2 bug worked around: a task inside `start()`/`stop()` resets the stage's start time, so only back-to-back tasks are used.
  - Code test on soarserver-5 (soarserver-1's GPUs had 4.9 GB free): seed 42 bit-identical to the old code on the same L4 (16 scores, all test probabilities); seed 43 differs; E1 and E3 pass; `strace` → `/student` removed from `PATH`. Smoke runs: `runs/2026-11-05_03-55-51_ovr_smoke/`, `runs/2026-11-05_04-11-28_ovr_s43_smoke/`.
  - soarserver-5 idle: 101 W (GPU 17 measured, CPU 30 and RAM 54 estimated). In the smoke runs the GPU was ≈ 40% of the total.
- [x] Measured runs on soarserver-5, 2026-11-05 (commit `1aa9276`): `runs/2026-11-05_04-24-19_ovr/` (seed 42 + benchmark, 2 h 23 min), `runs/2026-11-05_06-46-59_ovr_s43/`, `runs/2026-11-05_08-28-23_ovr_s44/` (1 h 41 min each). Tables: `reports/energy_tables.md`. E1, E2 (coverage ≥ 0.979), E3 pass in all three.
  - Routes (total kWh, mean ± SD; ratio to joint): joint 0.111 ± 0.020; specialists + merge (all grids) 0.091 ± 0.006 (0.84×); headline method only 0.078 (0.72×); ensemble 0.067 (0.62×). GPU-only ratios almost the same (0.82 / 0.71 / 0.62). The joint model's cost varies with early stopping (14 / 20 / 18 epochs).
  - Share of the total in training: GPU 46% (measured), RAM 35% and CPU 19% (estimated).
  - Inference (J per 1,000 predictions, total): joint 295, merge 294, ensemble 591, TF-IDF 29. Break-even: the merge route beats the ensemble route after ≈ 292k predictions; the joint route beats the ensemble route after ≈ 538k.
  - Adding a class (projection): 0.057 kWh (one specialist + merge) vs 0.111 (retrain joint).
  - Test macro-F1 (mean ± SD): joint 0.971 ± 0.006, ensemble 0.922 ± 0.010, headline TIES 0.903 ± 0.011. G3 fails for seeds 42 and 44 (TIES − ensemble −0.029 / −0.030), passes for 43 (+0.002).
- [x] 2026-11-18 (user): **ensemble, TF-IDF and majority baselines removed** from the whole pipeline; G3 dropped (no replacement); E3 keeps only merge ≈ joint; break-even table gone. Remaining scores bit-identical (checked by re-evaluating `runs/2026-10-28_13-56-18_ovr_smoke/`: all metrics, CIs and per-row probabilities equal). `reports/energy_tables.md` regenerated; joint and merge numbers unchanged.
- [x] 2026-11-18: `reports/k3_settings_rationale.md`: old Specialists A and B saw 1,090 / 972 `CHANGE_NUMERAL` rows as "not mine" (overlapped setting, MiB / PLOP; valid, labels stay true). User: overlapped = main k = 3 result, disjoint = ablation, both on seeds 42–44, C = `CHANGE_NUMERAL`.
- [x] k = 3 code (commits `7bac654` … `dc11c0f`): extended frozen head `models/base_k3` (byte-identical on both servers); overlapped reuses k = 2 A and B and trains C + 4-class joint; disjoint retrains A and B with their C "not mine" rows swapped for other rows (all other rows kept, so the swap is the only difference) and copies C and joint. Merges restore the exact base head (a 3-way average rounds it by ~1e-8). `energy_report.py`: measured table 5, table 4b + E3 for the k = 3 benchmark, E2 skips `adopt_*`.
  - Smoke runs on soarserver-5 (soarserver-1's GPUs had < 10 GB free): `runs/2026-11-18_13-44-02_ovr_smoke/` (k = 2; equals the 2026-11-05 smoke run there), `runs/2026-11-18_13-51-32_ovr_k3_smoke/`, `runs/2026-11-18_13-56-27_ovr_k3_dis_smoke/`. Adopt: A and B logits within 0.0015 of the k = 2 run, same signs.
  - soarserver-5 was moved to new commits with `git reset --hard` after checking that the untracked run files there were byte-identical to the committed ones (a plain `git pull` refuses to overwrite untracked files).
- [x] **Measured k = 3 chain on soarserver-5, 2026-11-18 14:05–20:33** (`src/run_k3.sh`, commit `dc11c0f`): overlapped `runs/2026-11-18_14-05-01_ovr_k3/` (+ benchmark), `…15-38-21_ovr_k3_s43/`, `…16-42-20_ovr_k3_s44/`; disjoint `runs/2026-11-18_17-42-00_ovr_k3_dis/`, `…18-37-41_ovr_k3_dis_s43/`, `…19-30-45_ovr_k3_dis_s44/`. E1, E2 (coverage ≥ 0.978), E3 (k = 2 and k = 3) pass in all. Tables: `reports/k3_overlapped_vs_disjoint.md`, `reports/energy_tables.md` (§4b, measured §5).
  - Test macro-F1 (4 classes), headline = TIES in all 6: joint 0.968 ± 0.003; merge overlapped 0.885 ± 0.025 (0.871 / 0.913 / 0.870; Δ vs joint −0.095 / −0.059 / −0.097, all CIs exclude 0); disjoint 0.872 ± 0.006.
  - Disjoint − overlapped (headline, paired): +0.007 [−0.001, +0.015], −0.041 [−0.049, −0.034], −0.003 [−0.010, +0.005]; mean −0.012 ± 0.026. Average, TA and DARE-TIES are lower in the disjoint setting in most seeds.
  - Overlapped A / B claim ≤ 2.4% of C test rows; disjoint B claims 41–52% (A ≤ 2.9%), so G2 fails in all disjoint runs (B), and G1 fails for disjoint B, seed 44 (val AUC 0.982 vs joint 0.996). The merged model gives few C rows to B even then (19–39 of 907).
  - Energy (total kWh): add C (Specialist C + 3-way merge, all grids) 0.042 ± 0.003 vs retrain the 4-class joint 0.068 ± 0.007 (0.62×); whole k = 3 merge route 0.109 (1.60×). The projection (0.057 vs 0.111) overestimated both: C has half A's rows, and the 4-class joint stopped after 10–12 epochs (k = 2 joint: 14–20). Inference: merge = joint per prediction (295 J / 1,000).
- [ ] Write up k = 3 (results above; open question for the user: is a −0.06 to −0.10 merge gap acceptable, or try remedies such as `NEG_RATIO=2` or a wider TIES λ grid).
- [ ] Write `reports/energy_report.md` (protocol, results, limitations: CPU and RAM estimated, PUE 1, the CPU estimate can't see light CPU work).
