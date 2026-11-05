# Results: `runs/2026-11-05_04-11-28_ovr_s43_smoke` (one-vs-rest specialists, 1 'not mine' row per own row)

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1). The joint model learns all 3 labels on all rows. Input `edit`, start `models/base` (shared 3-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 43.

| model                                        | loss                  | training rows A / B / Other   | rows   | epochs run   | best epoch   | early stopping on   | best value   | minutes   |
|:---------------------------------------------|:----------------------|:------------------------------|:-------|:-------------|:-------------|:--------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 200 / 100 / 100               | 400    | 2            | 2            | val own-class AUC   | 0.6521       | 0.2       |
| Specialist B (is it B?)                      | binary CE on output 1 | 100 / 200 / 100               | 400    | 2            | 2            | val own-class AUC   | 0.6087       | 0.2       |
| Joint baseline (all training rows, 3 labels) | 3-class cross-entropy | 200 / 200 / 200               | 600    | 2            | 2            | val macro-F1        | 0.2456       | 0.2       |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.7069       | 0.5904        |
| 2       | 0.6862       | 0.6521        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.6971       | 0.5726        |
| 2       | 0.6841       | 0.6087        |

</details>

<details><summary>Joint baseline (all training rows, 3 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.1035       | 0.174          |
| 2       | 1.0941       | 0.2456         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   | G2   | Platt [coef, intercept]   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:--------------------|:-----|:--------------------------|
| Specialist A (is it A?) | 0.6521          | 0.7150                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               | pass | 1.137, -0.641             |
| Specialist B (is it B?) | 0.6087          | 0.6639                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               | pass | 1.088, -0.702             |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads outputs 0 (A) and 1 (B) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B and p_Other = (1 − p_A)(1 − p_B) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.1667         | 0.1667                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.5              | 0.1667         | 0.1667                      | 2                |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.0 | 0.1667         | 0.1873                      | 1                |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.0 | 0.1667         | 0.2995                      | 1                |

Headline merge (best validation macro-F1): **Merged: weight average (mergekit linear)**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 0.0e+00, bf16 inference), ties: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 0.0e+00, bf16 inference), dare_ties: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 0.0e+00, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.5    | 1.0    |
|:-------------|:-------|:-------|
| val macro-F1 | 0.1667 | 0.1667 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.1667 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.1667 |

## Test results (300 rows: A 100, B 100, Other 100)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.6056          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               |
| Specialist B (is it B?) | 0.5926          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               |

3-class models. Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                               | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                                      | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                        | 0.5833     | 0.5863            | 0.5833         | 0.5823 [0.526, 0.637] | 0.7519 [0.706, 0.793] | +0.3845 [+0.317, +0.446]       | –                                 |
| CodeBERT, no fine-tuning                            | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5034 [0.453, 0.552] | -0.0312 [-0.078, +0.012]       | –                                 |
| Joint baseline (all training rows, 3 labels)        | 0.3433     | 0.2793            | 0.3433         | 0.1978 [0.165, 0.235] | 0.5921 [0.541, 0.640] | –                              | –                                 |
| Ensemble: both specialists run separately           | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5892 [0.540, 0.636] | -0.0312 [-0.078, +0.011]       | –                                 |
| Merged: weight average (mergekit linear) (headline) | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5788 [0.532, 0.624] | -0.0312 [-0.078, +0.011]       | +0.0000 [+0.000, +0.000]          |
| Merged: task arithmetic                             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5790 [0.533, 0.624] | -0.0312 [-0.078, +0.011]       | +0.0000 [+0.000, +0.000]          |
| Merged: TIES                                        | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5871 [0.541, 0.632] | -0.0312 [-0.078, +0.011]       | +0.0000 [+0.000, +0.000]          |
| Merged: DARE-TIES                                   | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5881 [0.541, 0.633] | -0.0312 [-0.078, +0.011]       | +0.0000 [+0.000, +0.000]          |

**G3** (headline merge at most 0.02 macro-F1 below the ensemble): Δ +0.0000 → **pass**.

What the calibration adds:

| model                                     | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:------------------------------------------|:----------------------------------------|:----------------------|
| Ensemble: both specialists run separately | 0.2762                                  | 0.1667                |
| Merged: weight average (mergekit linear)  | 0.1667                                  | 0.1667                |
| Merged: task arithmetic                   | 0.1667                                  | 0.1667                |
| Merged: TIES                              | 0.1800                                  | 0.1667                |
| Merged: DARE-TIES                         | 0.2734                                  | 0.1667                |

Per class, precision:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.3333 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                 | 0.6163 | 0.5833 | 0.5593  |
| CodeBERT, no fine-tuning                     | 0.3333 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.5000 | 0.3379 | 0.0000  |
| Ensemble: both specialists run separately    | 0.0000 | 0.0000 | 0.3333  |
| Merged: weight average (mergekit linear)     | 0.0000 | 0.0000 | 0.3333  |
| Merged: task arithmetic                      | 0.0000 | 0.0000 | 0.3333  |
| Merged: TIES                                 | 0.0000 | 0.0000 | 0.3333  |
| Merged: DARE-TIES                            | 0.0000 | 0.0000 | 0.3333  |

Per class, recall:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 1.0000 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                 | 0.5300 | 0.5600 | 0.6600  |
| CodeBERT, no fine-tuning                     | 1.0000 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.0500 | 0.9800 | 0.0000  |
| Ensemble: both specialists run separately    | 0.0000 | 0.0000 | 1.0000  |
| Merged: weight average (mergekit linear)     | 0.0000 | 0.0000 | 1.0000  |
| Merged: task arithmetic                      | 0.0000 | 0.0000 | 1.0000  |
| Merged: TIES                                 | 0.0000 | 0.0000 | 1.0000  |
| Merged: DARE-TIES                            | 0.0000 | 0.0000 | 1.0000  |

Per class, f1:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.5000 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                 | 0.5699 | 0.5714 | 0.6055  |
| CodeBERT, no fine-tuning                     | 0.5000 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.0909 | 0.5026 | 0.0000  |
| Ensemble: both specialists run separately    | 0.0000 | 0.0000 | 0.5000  |
| Merged: weight average (mergekit linear)     | 0.0000 | 0.0000 | 0.5000  |
| Merged: task arithmetic                      | 0.0000 | 0.0000 | 0.5000  |
| Merged: TIES                                 | 0.0000 | 0.0000 | 0.5000  |
| Merged: DARE-TIES                            | 0.0000 | 0.0000 | 0.5000  |

Per class, auc:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                 | 0.7588 | 0.7292 | 0.7678  |
| CodeBERT, no fine-tuning                     | 0.5494 | 0.4649 | 0.4960  |
| Joint baseline (all training rows, 3 labels) | 0.6438 | 0.5675 | 0.5652  |
| Ensemble: both specialists run separately    | 0.6097 | 0.5921 | 0.5657  |
| Merged: weight average (mergekit linear)     | 0.5834 | 0.5734 | 0.5796  |
| Merged: task arithmetic                      | 0.5834 | 0.5738 | 0.5798  |
| Merged: TIES                                 | 0.6020 | 0.5810 | 0.5783  |
| Merged: DARE-TIES                            | 0.6008 | 0.5827 | 0.5808  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Joint baseline (all training rows, 3 labels): `[[5, 95, 0], [2, 98, 0], [3, 97, 0]]`
- Ensemble: both specialists run separately: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: weight average (mergekit linear): `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: task arithmetic: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: TIES: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: DARE-TIES: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 0.698   | 0.655   | 0.850       | 0.001           | 0.244               | 0.145               | 0.277                   | 0.358                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage    | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:---------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check    | 0.5       | 0.0001    | 0.0003    | 0.0005    | 0.0008      | 0                            | 0.018                    | 17.0         |
| spec_b   | 0.2       | 0.0002    | 0.0001    | 0.0002    | 0.0004      | 0                            | 0.103                    | 49.0         |
| joint    | 0.2       | 0.0002    | 0.0001    | 0.0002    | 0.0005      | 0                            | 0.025                    | 53.4         |
| spec_a   | 0.2       | 0.0002    | 0.0001    | 0.0002    | 0.0004      | 0                            | 0.026                    | 51.3         |
| merge    | 0.5       | 0.0003    | 0.0003    | 0.0004    | 0.0010      | 0                            | 0.13                     | 40.4         |
| evaluate | 2.5       | 0.0013    | 0.0013    | 0.0023    | 0.0048      | 0                            | 0.01                     | 30.6         |

