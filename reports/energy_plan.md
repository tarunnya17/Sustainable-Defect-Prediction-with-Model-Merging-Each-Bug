# Plan: measuring the experiment's energy and carbon with CodeCarbon

**Status: approved and implemented, 2026-11-05** (drafted 2026-11-03 for a personal PC; on 2026-11-05 the user moved the measured runs to soarserver-5, see "Hardware"). Summary with diagrams: `reports/energy_pipeline.md`.

**Change 2026-11-18 (user decision):** the ensemble, the TF-IDF baseline and the majority baseline were removed from the whole pipeline, and with them the ensemble route, the break-even table, the ensemble half of E3 and check G3. Struck-through items below are no longer computed. The 3 measured runs still contain their numbers (their `evaluate` stage also includes the TF-IDF fit and the ensemble pass).

## Context

The paper should report the computational sustainability of the method. The question is whether "two one-vs-rest specialists + mergekit merge" is cheaper or dearer than the jointly trained model, both to obtain and to use. The measurement method should follow the literature (Strubell 2019, Schwartz 2020, Henderson 2020, Lannelongue 2021, Luccioni 2023/2024, Bouza 2023, Cruz 2021) and be reproducible.

Facts that shape the plan (checked on 2026-11-03):

- **GPU:** CodeCarbon 3.3.2 measures the GPU through NVML's cumulative energy counter, and always for the whole device.
- **CPU:** it measures the CPU via RAPL if readable. Otherwise it estimates it from the rated power (TDP) and load.
- **RAM:** it always estimates RAM from the number of memory modules, even when RAPL is readable.
- **Location:** set by hand with the offline tracker, so there is no IP lookup.
- **Why not soarserver-1:** its GPUs are shared, and its RAPL counters are root-only.
- **CPU estimate (checked 2026-11-05 in the 3.3.2 source):** without RAPL, CodeCarbon in machine mode uses TDP × (0.1 + 0.9 × load³), with the *machine-wide* load. So other users' CPU work would be counted as ours (check E1).
- **Task API (tested 2026-11-05):** a task (`start_task` / `stop_task`) inside a tracker's `start()` / `stop()` resets the tracker's start time: an 11 s stage with a 3 s task was reported as 7 s. So the scripts use **only tasks, back to back** (see "Measurement protocol").

User decisions (2026-11-03):

- **Scope:**
  - training cost (joint vs specialists + merge ~~vs ensemble~~);
  - inference cost;
  - cost of adding a class (projected now, measured when k = 3 exists).
  - No whole-project footprint.
- **Hardware (changed 2026-11-05):** measured runs on **soarserver-5** instead of the personal PC. Code is written and smoke-tested on soarserver-1; only runs go to soarserver-5 (code there through git, results back through rsync; nothing is edited there). Whole-machine mode, as before.
- **Repetitions:** **3 seeds** (42, 43, 44), one full run each.

soarserver-5 (checked 2026-11-05):

| | |
|---|---|
| GPU | 1 × NVIDIA L4, 23,034 MiB, power limit 72 W, driver 595.84 |
| CPU / RAM | 2 × Xeon Silver 4510 (48 threads), 755 GB RAM |
| RAPL | present, **root-only** → CPU estimated |
| Others | quiet (load 0.14), but not exclusive: two idle sessions of other users, a VM ("MergeSE") running for 99 days, occasional admin logins |
| Home | `/student` is NFS with `sec=krb5p`; tickets last 10 h (renewable 7 days), shorter than the 3 seeds |

User decisions (2026-11-05):

- **CPU energy is estimated** (RAPL is root-only; no request to the admin). Named as a limitation.
- **PUE 1** in the main numbers ("IT energy only"), plus one CO₂e row × 1.56 (Uptime Institute 2024 average).
- **Other users: log, flag, rerun** (check E1).
- **Headline number (after a literature check):** total kWh (GPU measured + CPU and RAM estimated), always with the GPU / CPU / RAM split; the route, inference and adding-a-class tables also give **GPU kWh alone** (measured, a lower bound) and its ratios. Total is what Strubell 2019, Henderson 2020, Wang 2023 and Luccioni 2024 report; GPU only is what Dodge 2022, the BLOOM paper (2023) and ML.ENERGY (2025) report, each calling it an underestimate. In the smoke runs the GPU was about 40% of the total; CPU 30 W and RAM 54 W are near-constant estimates.
- **Launched with the estimates** (no request to the admin for RAPL or IPMI): seeds 42 (+ benchmark), 43, 44 started on soarserver-5 at 04:24 on 2026-11-05, commit `1aa9276`.
- The defaults below are **kept**:
  - **Main number:** energy (kWh). CO₂e is derived from it:
    - kWh × the carbon intensity CodeCarbon has for the location (`CC_COUNTRY=CAN`, `CC_REGION=saskatchewan`, the defaults of `run_pilot.sh`: both servers are at USask);
    - plus a sensitivity table (world average 475 g/kWh, Canada 170, Saskatchewan ≈ 660).
  - Embodied (manufacturing) emissions are excluded and named as a limitation.
  - **What a seed changes:** the training seed (data order, dropout), the "not mine" draw and DARE's random drop. The split, the base head and the bootstrap stay at 42, so the test rows and bootstrap resamples are the same for every seed.
  - **Where the paper's numbers come from:** the L4 won't reproduce the A100's bit-identical scores. So the paper's accuracy *and* energy numbers come from the 3 soarserver-5 runs; the soarserver-1 runs stay as earlier results.

## Measurement protocol (becomes the paper's method section)

1. **Preflight** (`src/energy_check.py`, every run). It records:
   - GPU, driver, power limit;
   - whether the NVML energy counter works, and bf16 support (train.py uses bf16);
   - CPU and RAM, and whether RAPL (package + dram) is readable;
   - CodeCarbon's CPU mode, the TDP it found and the RAM power it assumes;
   - OS and library versions;
   - the hostname, git commit, branch, and whether `src/` or `requirements.txt` had uncommitted changes;
   - who else is on the machine (logged-in users, load, processes of others on the GPU).

   It also measures **idle power** for 5 minutes (30 s for smoke runs), including the CPU use of everything else on the machine (`foreign_cpu_cores`, the baseline for E1).
2. **Blocks** (CodeCarbon's task API only, back to back, because of the start-time reset above). Each script makes one `OfflineEmissionsTracker` (machine mode, location from env, PUE 1, no CSV of its own) and cuts its work into blocks that follow each other without gaps. A stage's energy is the sum of its blocks.
   - `spec_a`, `spec_b`, `joint` (train.py): `setup`, `train` (`trainer.train()`), `finish`;
   - `merge`: `setup`, `checks`, `grid_<method>`, `final_<method>`;
   - `evaluate`: `all`;
   - `check` (energy_check.py): `idle`;
   - `bench`: one block per configuration × repetition.

   Each block appends a row to `<run>/results/energy.csv`:
   - stage, task, seed, the process ID (a stage rerun with `FROM=` is told apart from its first attempt; only the latest counts);
   - all CodeCarbon fields (duration, cpu/gpu/ram energy and power, total, emissions);
   - the units of work: train rows, epochs run, steps, Trainer `state.total_flos`; merges; predictions; forward passes;
   - **who else used the machine:** the most foreign processes seen on our GPU (NVML, every 5 s), and `foreign_cpu_cores`: the machine's busy CPU time minus our process tree's, divided by the duration (psutil; guest time of VMs not counted twice).

   Each script also appends its wall time (since the process started) to `<run>/results/wall.csv` for E2.
4. **Inference benchmark** (`src/energy_bench.py`, once, on the seed-42 run).
   - **Rows:** validation rows (2,838). This keeps the rule that only evaluate.py reads test rows; energy doesn't depend on labels.
   - **Configurations:**
     - joint;
     - headline merge;
     - ~~ensemble (Specialist A pass + Specialist B pass);~~ (removed 2026-11-18)
     - ~~TF-IDF baseline (CPU);~~ (removed 2026-11-18)
     - `idle` (sleep, for the dynamic-power baseline).
   - **Procedure:**
     - one warm-up pass per configuration;
     - each measurement loops over the rows K times so that it lasts at least 60 s (A100 NVML sampling issue, Yang et al.);
     - 10 repetitions of each configuration, run in an order shuffled with seed 42.
5. **Run conditions** (Cruz 2021):
   - before launch: `nvidia-smi` shows no process; `who` and the load are checked;
   - during the runs: no interactive use, no VS Code or Claude session on soarserver-5. The chain is launched over SSH from soarserver-1 and left alone until it should be done;
   - 60 s pause between stages;
   - the order of the three trainings rotates with the seed (42: A, B, joint; 43: B, joint, A; 44: joint, A, B);
   - `HOME` is set to `.cache/home`, so a run never reads the Kerberos-protected home directory after its ticket expires.

## Code changes

- `requirements.txt`: add `codecarbon==3.3.2`. Install with uv; a `--dry-run` first confirms torch and transformers don't change.
- `src/common.py`:
  - `energy_tracker(stage)`: `OfflineEmissionsTracker` in machine mode with `country_iso_code` / `region` from `CC_COUNTRY` / `CC_REGION`, PUE 1, `output_methods=[]` (no CSV of its own), `log_level="warning"` (so fallback warnings reach the logs).
  - `measured(tracker, run, stage, task, seed, **work)`: context manager around `start_task` / `stop_task`. It yields a dict the block can fill with units of work, and on exit appends labels + pid + `asdict(EmissionsData)` + units of work + `foreign_gpu_procs` (`pynvml`, comes with codecarbon) + `foreign_cpu_cores` (psutil) to `energy.csv`.
  - `energy_rows(run)`: `energy.csv` (or `wall.csv`) with only each stage's latest attempt; `log_wall(run, stage, seed)`.
  - `ovr_rows(..., seed=SEED)`: new parameter. `SEED` stays 42.
- `src/train.py`: `--seed` (default 42) passed to `set_seed`, `TrainingArguments(seed, data_seed)` and `ovr_rows`; recorded in `settings`. Blocks `setup`, `train` (rows, epochs, steps, `total_flos`), `finish`.
- `src/merge.py`: seed read from `spec_a_train.json` settings and passed to `set_seed` and `MergeOptions(random_seed=...)`. Blocks `setup`, `checks`, `grid_<method>` (merges = grid size), `final_<method>`.
- `src/evaluate.py`: one block `all` (evaluation is reported but not part of any route). ~~`make_tfidf()` split out of `baselines()` for the benchmark; scores unchanged.~~ (TF-IDF and majority removed 2026-11-18)
- **New `src/energy_check.py`:** preflight + idle baseline, written to `<run>/results/machine.json`; the idle row goes to `energy.csv`.
- **New `src/energy_bench.py`:** `--run-dir --reps 10 --min-secs 60`. It reuses `predict_logits`, `load_model`, `tokenized`, `combine_ovr`, `headline_merge` ~~, and `make_tfidf()` from evaluate.py; the TF-IDF fit stays outside measurement~~.
- `src/run_pilot.sh`:
  - `SEED` (default 42; folder suffix `_s<seed>` when not 42);
  - `CC_COUNTRY` / `CC_REGION` default to `CAN` / `saskatchewan`;
  - `export CUDA_DEVICE_ORDER=PCI_BUS_ID` (so CUDA's GPU index = NVML's, and CodeCarbon measures the GPU we use);
  - `HOME=.cache/home` (no home-directory access during a run);
  - a non-smoke run refuses to start with uncommitted changes in `src/` or `requirements.txt`;
  - stage 0 `energy_check` (`FROM` now defaults to 0);
  - rotation of the training order and 60 s pauses (`PAUSE`; 0 for smoke runs);
  - `BENCH=1` adds stage 7 `energy_bench`.
- `src/report.py`: a small per-run energy table (minutes and kWh per stage, GPU/CPU/RAM split, foreign use) in `summary.md`.
- **New `src/energy_report.py`:** `--runs <s42> <s43> <s44>` prints the paper's tables (see Analysis) and checks E1–E3, using pandas and scipy only.
- **Docs:**
  - `CLAUDE.md`: energy design, new files, soarserver-5 setup and workflow, status;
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
   - ~~Ensemble = `spec_a` + `spec_b`.~~ (removed 2026-11-18)

   The table shows kWh per route next to test macro-F1 (from `test_metrics.json`), the per-seed paired ratios Merge/Joint ~~and Ensemble/Joint~~, and their mean. With n = 3 there are no p-values.
4. **Inference:** J per 1,000 predictions (total and idle-subtracted), mean ± SD over the 10 repetitions. Pairs are compared with `scipy.stats.mannwhitneyu` plus Cliff's δ (= 2U/(n₁n₂) − 1). ~~**Break-even**: the number of predictions N* after which the ensemble's cheaper training is outweighed by its 2× inference.~~ (removed 2026-11-18)
5. **Adding a class (projection, labelled as such):** one more specialist (mean specialist kWh) + one merge stage vs retraining the joint model. Measured for real once the k = 3 design exists (CLAUDE.md: k = 3 comes later).
6. **CO₂e:** kWh × intensity, with the sensitivity rows, and one row × PUE 1.56.
7. **Limitations:**
   - software measurement is a lower bound (Fischer 2025: −20–30%; power-supply losses not seen);
   - NVML sampling;
   - CPU estimated (RAPL root-only on soarserver-5); RAM always estimated;
   - PUE 1 = IT energy only (the server room's cooling not counted; one row × 1.56);
   - embodied emissions excluded;
   - past runs not counted.

## Checks fixed before the first measured run (in energy_report.py)

- **E1 (clean measurement):** in every block of a run, no foreign GPU process, and `foreign_cpu_cores` ≤ the run's idle value + 1.0; no CodeCarbon warning about the GPU in the logs. A seed that fails E1 is rerun.
- **E2 (bookkeeping):** the blocks of every stage (except the benchmark, which loads models outside its blocks on purpose) cover ≥ 90% of the stage's wall time. (Was "task energies ≤ stage total"; there is no stage total any more, see "Task API".) Smoke runs fail E2, because their stages last only seconds.
- **E3 (sanity):** joint and headline-merge inference energy per 1,000 predictions agree within 5% (identical architecture, one pass). ~~The ensemble is 2× ± 15%.~~

## Verification

1. **Code test** (energy numbers there are meaningless). Planned on soarserver-1, but on 2026-11-05 its four GPUs had only 4.9 GB free each, so it ran on soarserver-5. Because the L4 does not reproduce the A100's 0.4109, "seed 42 is unchanged" is checked by a smoke run of the *old* code (commit `ef48250`) and of the new code on the same L4:
   - install codecarbon (dry-run first: only additions);
   - `SMOKE=1 BENCH=1 bash src/run_pilot.sh` must finish; the joint model's val macro-F1 must equal the old code's smoke run on the same GPU;
   - `energy.csv` must have rows for every stage; `machine.json` must say what is measured vs estimated;
   - `SEED=43 SMOKE=1 …` must give a different specialist score (proves the seed takes effect);
   - `energy_report.py` on the two smoke runs: tables print without errors;
   - the smoke run under `strace -f -e trace=%file` opens no path under `/student`.
2. **Measured runs on soarserver-5:**
   - `.venv` rebuilt there (CLAUDE.md recipe, plus codecarbon), `git clone` from soarserver-1, `models/base/` copied (479 MB, same MD5; `data/pilot.parquet` is in git);
   - read `machine.json` and the GPU / CPU / RAM split of the smoke run (done: GPU ≈ 40% of the total; the user chose total + a GPU-only column);
   - `SEED=42 BENCH=1`, `SEED=43`, `SEED=44` full runs, chained and detached, launched over SSH and left alone;
   - the user logs in to soarserver-5 (or runs `kinit -R` there) before the results are fetched, because SSH key login needs a valid ticket there;
   - `rsync` each run back without `models/`, then `energy_report.py`;
   - check E1–E3 (rerun a seed that fails E1), then write `reports/energy_report.md`.

## k = 3: measuring "adding a class" (added 2026-11-18)

User decisions (2026-11-18): class C = `CHANGE_NUMERAL`; **overlapped** setting = main result, **disjoint** = ablation (`reports/k3_settings_rationale.md`); seeds 42, 43, 44 for both.

- **Overlapped run per seed** (`K=3 SOURCE_RUN=<k = 2 run of that seed>`):
  - Specialists A and B are taken from the measured k = 2 run (`adopt_*` stages, not counted).
  - Specialist C and a 4-class joint model are trained, then A, B and C are merged (the same 4 grids).
- **Disjoint run per seed** (`K=3 DISJOINT=1 SOURCE_RUN=<overlapped run>`):
  - A and B are retrained without any C row.
  - C and the joint model are copied from the overlapped run.
- **`energy_report.py --runs <k2 ×3> --k3-runs <ovl ×3> --dis-runs <dis ×3>`**, table 5, measured:
  - add a class = `spec_c` + `merge`, vs `joint` (4 classes);
  - plus the whole k = 3 merge route (A, B from k = 2, + C + merge) and the disjoint add-a-class route.
  - The projection stays beside it.
- **Checks:** E1 and E2 also cover the k = 3 runs. The benchmark (E3) runs once, on the seed-42 overlapped run (`BENCH=1`).
