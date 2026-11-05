# Plan: measuring the experiment's energy and carbon with CodeCarbon

**Status: draft, 2026-11-03. Not approved and not implemented.** Summary with diagrams: `reports/energy_pipeline.md`.

## Context

The paper should report the computational sustainability of the method. The question is whether "two one-vs-rest specialists + mergekit merge" is cheaper or dearer than the jointly trained model, both to obtain and to use. The measurement method should follow the literature (Strubell 2019, Schwartz 2020, Henderson 2020, Lannelongue 2021, Luccioni 2023/2024, Bouza 2023, Cruz 2021) and be reproducible.

Facts that shape the plan (checked on 2026-11-03):

- **GPU:** CodeCarbon 3.3.2 measures the GPU through NVML's cumulative energy counter, and always for the whole device.
- **CPU:** it measures the CPU via RAPL if readable. Otherwise it estimates it from the rated power (TDP) and load.
- **RAM:** it always estimates RAM from the number of memory modules, even when RAPL is readable.
- **Location:** set by hand with the offline tracker, so there is no IP lookup.
- **Why not the server:** soarserver-1 is shared, and its RAPL counters are root-only.

User decisions (2026-11-03):

- **Scope:**
  - training cost (joint vs specialists + merge vs ensemble);
  - inference cost;
  - cost of adding a class (projected now, measured when k = 3 exists).
  - No whole-project footprint.
- **Hardware:** measured runs on the user's **personal PC that nobody else uses**. So CodeCarbon runs in whole-machine mode, and the CPU is measured if RAPL is readable there (RAM stays an estimate).
- **Repetitions:** **3 seeds** (42, 43, 44), one full run each.

Defaults, not yet confirmed by the user (change before implementing):

- **Main number:** energy (kWh). CO₂e is derived from it:
  - kWh × the carbon intensity CodeCarbon has for the PC's location (`CC_COUNTRY`, `CC_REGION`, set by the user);
  - plus a sensitivity table (world average 475 g/kWh, Canada 170, Saskatchewan ≈ 660).
- **PUE = 1** (a personal PC has no data-centre cooling). Embodied (manufacturing) emissions are excluded and named as a limitation.
- **What a seed changes:** the training seed (data order, dropout), the "not mine" draw and DARE's random drop. The split, the base head and the bootstrap stay at 42, so the test rows and bootstrap resamples are the same for every seed.
- **Where the paper's numbers come from:** a different GPU won't reproduce the server's bit-identical scores. So the paper's accuracy *and* energy numbers come from the 3 PC runs; the server runs stay as earlier results.

## Measurement protocol (becomes the paper's method section)

1. **Preflight** (`src/energy_check.py`, every run). It records:
   - GPU, driver, power limit;
   - whether the NVML energy counter works, and bf16 support (train.py uses bf16);
   - CPU and RAM, and whether RAPL (package + dram) is readable;
   - OS and library versions;
   - other processes on the GPU (a warning only).

   It also measures **idle power** for 5 minutes (30 s for smoke runs). If RAPL isn't readable, it prints the one-line `sudo chmod` that lets CodeCarbon read it on your own PC.
2. **Stage totals.** Each script runs one `OfflineEmissionsTracker` from start to end (machine mode, location from env). Each writes one row to `<run>/results/emissions.csv` (`experiment_name` = stage). The stages are:
   - `spec_a`, `spec_b`, `joint` (train.py);
   - `merge`;
   - `evaluate`.
3. **Sub-blocks**, using CodeCarbon's task API (`start_task` / `stop_task`):
   - training (`trainer.train()`);
   - merge `checks`, `grid_<method>`, `final_<method>`;
   - inference benchmark blocks.

   Each sub-block appends a row to `<run>/results/energy.csv`: stage, task, seed, the CodeCarbon fields (duration, cpu/gpu/ram energy and power, total) and the units of work. Units of work are:
   - train rows, epochs run, steps, Trainer `state.total_flos`;
   - merges in a grid;
   - predictions;
   - the number of foreign GPU processes seen.
4. **Inference benchmark** (`src/energy_bench.py`, once, on the seed-42 run).
   - **Rows:** validation rows (2,838). This keeps the rule that only evaluate.py reads test rows; energy doesn't depend on labels.
   - **Configurations:**
     - joint;
     - headline merge;
     - ensemble (Specialist A pass + Specialist B pass);
     - TF-IDF baseline (CPU);
     - `idle` (sleep, for the dynamic-power baseline).
   - **Procedure:**
     - one warm-up pass per configuration;
     - each measurement loops over the rows K times so that it lasts at least 60 s (A100 NVML sampling issue, Yang et al.);
     - 10 repetitions of each configuration, run in an order shuffled with seed 42.
5. **Run conditions** (Cruz 2021):
   - no other programs and no interactive use;
   - sleep disabled; laptops on AC with a full battery;
   - 60 s pause between stages;
   - the order of the three trainings rotates with the seed (42: A, B, joint; 43: B, joint, A; 44: joint, A, B).
   - Optional: if a plug-in wattmeter is available, note its kWh reading per run as an external check.

## Code changes

- `requirements.txt`: add `codecarbon==3.3.2`. Install with uv; a `--dry-run` first confirms torch and transformers don't change.
- `src/common.py`:
  - `energy_tracker(run, stage)`: `OfflineEmissionsTracker` in machine mode with `country_iso_code` / `region` from `CC_COUNTRY` / `CC_REGION`, `output_dir=<run>/results`, `log_level="warning"` (so fallback warnings reach the logs).
  - `measured(tracker, run, stage, task, **work)`: context manager around `start_task` / `stop_task`. It yields a dict the block can fill with units of work, and on exit appends `asdict(EmissionsData)` + labels + the foreign-GPU-process count (via `pynvml`, which comes with codecarbon) to `energy.csv`.
  - `ovr_rows(..., seed=SEED)`: new parameter.
  - `SEED` stays 42.
- `src/train.py`: `--seed` (default 42) passed to `set_seed`, `TrainingArguments(seed, data_seed)` and `ovr_rows`; recorded in `settings`. Tracker around `main`, plus `measured(..., "train")` around `trainer.train()`, recording epochs, steps and `total_flos`.
- `src/merge.py`: seed read from `spec_a_train.json` settings and passed to `MergeOptions(random_seed=...)`. Tasks: `checks`, `grid_<method>` (merges = grid size), `final_<method>`.
- `src/evaluate.py`: stage tracker only (evaluation cost is reported separately and is not part of any route). No other change.
- **New `src/energy_check.py`:** preflight + idle baseline, written to `<run>/results/machine.json`; idle rows go to `energy.csv`.
- **New `src/energy_bench.py`:** `--run-dir --reps 10 --min-secs 60`. It reuses `predict_logits`, `load_model`, `tokenized`, `combine_ovr`, `headline_merge`, and `baselines()` from evaluate.py for TF-IDF; the fit stays outside measurement.
- `src/run_pilot.sh`:
  - `SEED` (default 42; folder suffix `_s<seed>` when not 42);
  - `CC_COUNTRY` / `CC_REGION` required;
  - `export CUDA_DEVICE_ORDER=PCI_BUS_ID` (so CUDA's GPU index = NVML's);
  - stage 0 `energy_check`;
  - rotation of the training order and 60 s pauses;
  - `BENCH=1` adds stage 7 `energy_bench`.
- `src/report.py`: a small per-run energy table (kWh per stage, GPU/CPU/RAM split) in `summary.md`.
- **New `src/energy_report.py`:** `--runs <s42> <s43> <s44>` prints the paper's tables (see Analysis), using pandas and scipy only.
- **Docs:**
  - `CLAUDE.md`: energy design, new files, PC setup, status;
  - `reports/energy_report.md`: protocol now, results after the runs.

## Analysis (energy_report.py)

1. **Setup table:**
   - hardware and versions (`machine.json`);
   - CodeCarbon version and mode;
   - which components are measured vs estimated;
   - location, intensity and its source, PUE 1;
   - idle power.
2. **Per stage:** minutes, GPU / CPU / RAM / total kWh, mean GPU W, training FLOPs. Mean ± SD over the 3 seeds, plus per-seed values.
3. **Routes:**
   - Joint = `joint`;
   - Merge = `spec_a` + `spec_b` + whole `merge` stage (all 4 methods' grids, because the method is chosen on validation). Also a "headline method only" lower bound;
   - Ensemble = `spec_a` + `spec_b`.

   The table shows kWh per route next to test macro-F1 (from `test_metrics.json`), the per-seed paired ratios Merge/Joint and Ensemble/Joint, and their mean. With n = 3 there are no p-values.
4. **Inference:** J per 1,000 predictions (total and idle-subtracted), mean ± SD over the 10 repetitions. Pairs are compared with `scipy.stats.mannwhitneyu` plus Cliff's δ (= 2U/(n₁n₂) − 1). **Break-even**: the number of predictions N* after which the ensemble's cheaper training is outweighed by its 2× inference.
5. **Adding a class (projection, labelled as such):** one more specialist (mean specialist kWh) + one merge stage vs retraining the joint model. Measured for real once the k = 3 design exists (CLAUDE.md: k = 3 comes later).
6. **CO₂e:** kWh × intensity, with the sensitivity rows.
7. **Limitations:**
   - software measurement is a lower bound (Fischer 2025: −20–30%; power-supply losses not seen);
   - NVML sampling;
   - CPU estimated if RAPL isn't readable; RAM always estimated;
   - embodied emissions excluded;
   - past runs not counted.

## Checks fixed before the first measured run (in energy_report.py)

- **E1 (clean measurement):** no foreign GPU process in any measured task of a run, and no CodeCarbon fallback warning for the GPU in the logs.
- **E2 (bookkeeping):** the sum of a stage's task energies ≤ its stage total. The share is reported.
- **E3 (sanity):** joint and headline-merge inference energy per 1,000 predictions agree within 5% (identical architecture, one pass). The ensemble is 2× ± 15%.

## Verification

1. **On the server, before the PC** (energy numbers there are meaningless because the GPU is shared; this only tests the code):
   - install codecarbon (dry-run first);
   - `SMOKE=1 CC_COUNTRY=CAN CC_REGION=saskatchewan bash src/run_pilot.sh` must finish;
   - the joint model's val macro-F1 must still be **0.4109** (proves seed 42 is unchanged);
   - `energy.csv` and `emissions.csv` must have rows for every stage, and E2 must pass.
   - `SEED=43 SMOKE=1 …` must give a different specialist score (proves the seed takes effect).
   - `BENCH=1` on the smoke run, then `energy_report.py` on the smoke runs: tables print without errors.
2. **On the PC:**
   - rebuild `.venv` (CLAUDE.md recipe, plus codecarbon);
   - `git clone`, and copy `models/base/` (479 MB; `data/pilot.parquet` is in git);
   - run `energy_check.py` and read what is measured vs estimated;
   - a smoke run, then `SEED=42 BENCH=1`, `SEED=43`, `SEED=44` full runs, chained;
   - then `energy_report.py`;
   - check E1–E3, then write `reports/energy_report.md`.
