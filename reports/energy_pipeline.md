# Energy measurement pipeline (CodeCarbon)

**Status: draft plan, 2026-11-03. Nothing is implemented or measured yet.** Full plan: `reports/energy_plan.md`.

## Question

Is "train two specialists, then merge them" cheaper or dearer in energy than training one joint model, and what does each model cost per prediction? The paper reports energy (kWh) as the main number and CO₂e derived from it.

## Pipeline

All measured runs happen on a personal PC that nobody else uses, so CodeCarbon can measure the whole machine. The pipeline runs three times, with seeds 42, 43 and 44.

```mermaid
flowchart TD
    S0["0 · energy_check.py<br/>hardware record, RAPL readable?<br/>5 min idle power"]
    A["Specialist A<br/>task: train"]
    B["Specialist B<br/>task: train"]
    J["Joint model<br/>task: train"]
    M["4 · merge.py<br/>tasks: checks, grid per method,<br/>final merge per method"]
    E["5 · evaluate.py<br/>test scores; stage total only"]
    R["6 · report.py<br/>per-run energy table"]
    BN["7 · energy_bench.py (seed 42 only)<br/>joint · merged · ensemble · TF-IDF · idle<br/>10 repetitions × ≥ 60 s, shuffled"]
    OUT[("results/<br/>machine.json · emissions.csv · energy.csv")]
    ER["energy_report.py over seeds 42, 43, 44<br/>stages · routes · inference · break-even<br/>CO₂e · checks E1–E3"]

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

## The three routes being compared

```mermaid
flowchart LR
    subgraph JR["Joint route"]
        j1["train joint"]
    end
    subgraph MR["Merge route"]
        m1["train A"] --> m3["merge grid<br/>+ final merges"]
        m2["train B"] --> m3
    end
    subgraph NR["Ensemble route"]
        e1["train A"]
        e2["train B"]
    end
    JR --> ji["1 forward pass<br/>per prediction"]
    MR --> mi["1 forward pass<br/>per prediction"]
    NR --> ni["2 forward passes<br/>per prediction"]
```

- **Training cost:** kWh of each route, next to its test macro-F1.
- **Inference cost:** joules per 1,000 predictions.
- **Break-even:** the number of predictions after which the ensemble's cheaper training is outweighed by its double inference.

## What is recorded

| Stage | Script | CodeCarbon blocks | Units of work |
|---|---|---|---|
| 0 Preflight | `energy_check.py` | idle | – |
| 3 Training ×3 | `train.py` | stage total + `train` | rows, epochs, steps, FLOPs |
| 4 Merge | `merge.py` | stage total + `checks`, `grid_<method>`, `final_<method>` | merges |
| 5 Evaluate | `evaluate.py` | stage total (not part of any route) | – |
| 7 Benchmark | `energy_bench.py` | one block per configuration × repetition | predictions |

## Values

### 1. Measured by CodeCarbon for every block

| Value | Unit | How it's obtained | Type |
|---|---|---|---|
| Duration | seconds | clock | measured |
| **GPU energy** | kWh | NVIDIA's built-in energy counter | **measured** (the main number) |
| GPU power | W | GPU energy ÷ duration | from the measurement |
| CPU energy and power | kWh, W | RAPL counter if readable on the PC | measured, or **estimated** from rated power × load if RAPL isn't readable |
| RAM energy and power | kWh, W | number of memory modules × ~5 W each | **always estimated** |
| **Total energy** | kWh | GPU + CPU + RAM | sum |
| CPU, GPU and RAM utilisation; RAM used | %, GB | sampled during the block | measured |
| CO₂e | kg | total energy × carbon intensity of the PC's location | computed |

On this GPU-heavy job, GPU energy should be most of the total, and it is the part that is properly measured.

### 2. Recorded next to each block (added by our scripts)

- **Labels:** stage, task and seed.
- **Units of work:**
  - training: rows, epochs run, steps, and FLOPs (HF Trainer's estimate);
  - merge: the number of merges in each grid;
  - benchmark: the number of predictions.
- **Validity check:** how many other processes were on the GPU during the block (check E1).
- **Once per run (preflight):**
  - the PC's hardware and software versions;
  - whether the NVML energy counter and RAPL work;
  - **idle power** of the whole PC, from 5 minutes doing nothing.

### 3. Computed in the analysis (`energy_report.py`)

- **Per stage:** kWh, with the GPU / CPU / RAM split, mean ± SD over the 3 seeds.
- **Per route:** kWh for Joint, Merge and Ensemble, the per-seed ratios Merge/Joint and Ensemble/Joint, and each route's test macro-F1 next to them.
- **Inference:** joules per 1,000 predictions for joint, merged, ensemble and TF-IDF, both total and with idle power subtracted.
- **Break-even:** how many predictions it takes before the ensemble's cheaper training is cancelled out by its double inference cost.
- **Adding a class:** projected cost of one more specialist + merge vs retraining the joint model.
- **CO₂e:** total kWh × carbon intensity, with a sensitivity table of other intensity values.
- **Hardware-independent cost:** FLOPs and GPU-hours.

Accuracy (macro-F1 and the rest) still comes from `evaluate.py`, unchanged.

## Checks (fixed before the first measured run)

- **E1:** no other process on the GPU during any measured block, and no GPU fallback warning.
- **E2:** a stage's blocks add up to no more than its stage total.
- **E3:** joint and merged inference cost agree within 5% (same architecture). The ensemble costs 2× ± 15%.

## Reporting

The paper reports:

- **Setup:** hardware and software versions; CodeCarbon version and mode; which parts were measured and which estimated; location, carbon intensity and its source; PUE = 1 (personal PC); idle power.
- **Results:** kWh per stage and per route (mean ± SD over 3 seeds); inference energy, with Mann-Whitney U and Cliff's δ; CO₂e with a sensitivity table.
- **Cost of adding a class:** projected from the k = 2 numbers until a k = 3 run exists.

**Limitations:**
- Software measurement is a lower bound (power-supply losses aren't seen).
- Manufacturing (embodied) emissions are excluded.
- Earlier runs are not counted.

## Still open

These defaults have not been confirmed yet:

- **Carbon intensity:** the PC's region via CodeCarbon, plus sensitivity values.
- **PUE:** 1.
- **Embodied emissions:** excluded.
- **What a seed changes:** training order, dropout, the "not mine" draw and DARE's random drop. The split and the base head stay fixed.
- **Target venue:** not decided.
