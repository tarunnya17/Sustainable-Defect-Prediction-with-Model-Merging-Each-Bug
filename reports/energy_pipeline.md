# Energy measurement pipeline (CodeCarbon)

**Status: implemented and smoke-tested 2026-11-05; the three measured runs started on soarserver-5 at 04:24 that day.** Full plan: `reports/energy_plan.md`.

**Change 2026-11-18 (user decision):** the ensemble, the TF-IDF baseline and the majority baseline were removed from the whole pipeline, and with them the ensemble route, the break-even table, the ensemble half of E3 and check G3. Struck-through items below are no longer computed. The 3 measured runs still contain their numbers (their `evaluate` stage also includes the TF-IDF fit and the ensemble pass).

## Question

Is "train two specialists, then merge them" cheaper or dearer in energy than training one joint model, and what does each model cost per prediction? The paper reports energy (kWh) as the main number and CO₂e derived from it.

## Pipeline

All measured runs happen on **soarserver-5** (one NVIDIA L4; quiet, but not only ours), launched over SSH from soarserver-1, where the code is written and tested. CodeCarbon measures the whole machine, so every block also records whether anyone else used it (check E1). The pipeline runs three times, with seeds 42, 43 and 44.

```mermaid
flowchart TD
    S0["0 · energy_check.py<br/>hardware, what is measured or estimated,<br/>git commit, 5 min idle power"]
    A["Specialist A<br/>task: train"]
    B["Specialist B<br/>task: train"]
    J["Joint model<br/>task: train"]
    M["4 · merge.py<br/>tasks: checks, grid per method,<br/>final merge per method"]
    E["5 · evaluate.py<br/>test scores; stage total only"]
    R["6 · report.py<br/>per-run energy table"]
    BN["7 · energy_bench.py (seed 42 only)<br/>joint · merged · idle<br/>10 repetitions × ≥ 60 s, shuffled"]
    OUT[("results/<br/>machine.json · energy.csv · wall.csv")]
    ER["energy_report.py over seeds 42, 43, 44<br/>stages · routes · inference<br/>CO₂e · checks E1–E3"]

    subgraph T["3 · train.py, order rotates with the seed"]
        A
        B
        J
    end

    S0 --> T
    A --> M
    B --> M
    M --> E
    J --> E
    E --> R --> BN
    S0 -.-> OUT
    T -.-> OUT
    M -.-> OUT
    E -.-> OUT
    BN -.-> OUT
    OUT --> ER
```

Solid arrows show the order of the stages. Dotted arrows show the measurements each stage writes. A 60 s pause separates the stages.

## The routes being compared

```mermaid
flowchart LR
    subgraph JR["Joint route"]
        j1["train joint"]
    end
    subgraph MR["Merge route"]
        m1["train A"] --> m3["merge grid<br/>+ final merges"]
        m2["train B"] --> m3
    end
    JR --> ji["1 forward pass<br/>per prediction"]
    MR --> mi["1 forward pass<br/>per prediction"]
```

- **Training cost:** kWh of each route, next to its test macro-F1.
- **Inference cost:** joules per 1,000 predictions.
- ~~**Break-even:** the number of predictions after which the ensemble's cheaper training is outweighed by its double inference.~~ (removed 2026-11-18)

## What is recorded

| Stage | Script | CodeCarbon blocks | Units of work |
|---|---|---|---|
| 0 Preflight | `energy_check.py` | `idle` | – |
| 3 Training ×3 | `train.py` | `setup`, `train`, `finish` | rows, epochs, steps, FLOPs (`train`) |
| 4 Merge | `merge.py` | `setup`, `checks`, `grid_<method>`, `final_<method>` | merges |
| 5 Evaluate | `evaluate.py` | `all` (not part of any route) | – |
| 7 Benchmark | `energy_bench.py` | one block per configuration × repetition | predictions, forward passes |

The blocks of a script follow each other without gaps, and a stage's energy is the sum of its blocks. (CodeCarbon 3.3.2 gets a stage total wrong when tasks run inside it, so there is no separate stage total.)

## Values

### 1. Measured by CodeCarbon for every block

| Value | Unit | How it's obtained | Type |
|---|---|---|---|
| Duration | seconds | clock | measured |
| **GPU energy** | kWh | NVIDIA's built-in energy counter | **measured** (the main number) |
| GPU power | W | GPU energy ÷ duration | from the measurement |
| CPU energy and power | kWh, W | RAPL is root-only on soarserver-5, so: rated power (TDP) × (0.1 + 0.9 × load³), machine-wide load | **estimated** |
| RAM energy and power | kWh, W | number of memory modules × ~5 W each | **always estimated** |
| **Total energy** | kWh | GPU + CPU + RAM | sum |
| CPU, GPU and RAM utilisation; RAM used | %, GB | sampled during the block | measured |
| CO₂e | kg | total energy × carbon intensity of the location (Saskatchewan) | computed |

GPU energy is the part that is properly measured. soarserver-5's L4 draws at most 72 W, so the CPU and RAM estimates may be a large share of the total; the smoke run shows the split.

### 2. Recorded next to each block (added by our scripts)

- **Labels:** stage, task, seed, process ID (a rerun stage replaces its first attempt).
- **Units of work:**
  - training: rows, epochs run, steps, and FLOPs (HF Trainer's estimate);
  - merge: the number of merges in each grid;
  - benchmark: the number of predictions.
- **Validity check (E1):** the most processes of others seen on the GPU during the block, and the CPU cores used by everything outside this run.
- **Once per run (preflight):**
  - the machine's hardware and software versions, and the git commit;
  - whether the NVML energy counter and RAPL work, and what CodeCarbon estimates (TDP, RAM watts);
  - **idle power** of the whole machine, from 5 minutes doing nothing.

### 3. Computed in the analysis (`energy_report.py`)

- **Per stage:** kWh, with the GPU / CPU / RAM split, mean ± SD over the 3 seeds.
- **Per route:** kWh for Joint and Merge ~~and Ensemble~~, the per-seed ratio Merge/Joint ~~and Ensemble/Joint~~, and each route's test macro-F1 next to them.
- **Inference:** joules per 1,000 predictions for joint and merged ~~, ensemble and TF-IDF~~, both total and with idle power subtracted.
- ~~**Break-even:** how many predictions it takes before the ensemble's cheaper training is cancelled out by its double inference cost.~~ (removed 2026-11-18)
- **Adding a class:** projected cost of one more specialist + merge vs retraining the joint model.
- **CO₂e:** total kWh × carbon intensity, with a sensitivity table of other intensity values and one row × PUE 1.56.
- **Hardware-independent cost:** FLOPs and GPU-hours.

Accuracy (macro-F1 and the rest) still comes from `evaluate.py`, unchanged.

## Checks (fixed before the first measured run)

- **E1:** no other process on the GPU during any measured block, other CPU use at most the idle value + 1 core, and no GPU fallback warning. A run that fails is rerun.
- **E2:** a stage's blocks cover at least 90% of its wall time.
- **E3:** joint and merged inference cost agree within 5% (same architecture). ~~The ensemble costs 2× ± 15%.~~

## Reporting

The paper reports:

- **Setup:** hardware and software versions; CodeCarbon version and mode; which parts were measured and which estimated; location, carbon intensity and its source; PUE = 1 (IT energy only; one row × 1.56); idle power.
- **Results:** kWh per stage and per route (mean ± SD over 3 seeds); inference energy, with Mann-Whitney U and Cliff's δ; CO₂e with a sensitivity table.
- **Cost of adding a class:** projected from the k = 2 numbers until a k = 3 run exists.

**Limitations:**
- Software measurement is a lower bound (power-supply losses aren't seen).
- CPU and RAM energy are estimates; the server room's cooling is not counted (PUE 1).
- Manufacturing (embodied) emissions are excluded.
- Earlier runs are not counted.

## Decided (2026-11-05)

- **Machine:** soarserver-5; CPU estimated (RAPL root-only); PUE 1 + one row × 1.56; other users: log, flag, rerun.
- **Kept:** carbon intensity of Saskatchewan via CodeCarbon plus sensitivity values; embodied emissions excluded; a seed changes training order, dropout, the "not mine" draw and DARE's random drop (split and base head fixed); the paper's numbers come from the 3 soarserver-5 runs.
- **Headline:** total kWh with the GPU / CPU / RAM split, plus GPU kWh alone (measured, a lower bound) in the route, inference and adding-a-class tables.
- **Still open:** target venue.
