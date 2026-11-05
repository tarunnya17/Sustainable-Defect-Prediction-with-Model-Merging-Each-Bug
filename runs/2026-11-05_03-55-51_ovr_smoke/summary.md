# Results: `runs/2026-11-05_03-55-51_ovr_smoke` (one-vs-rest specialists, 1 'not mine' row per own row)

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1). The joint model learns all 3 labels on all rows. Input `edit`, start `models/base` (shared 3-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 42.

| model                                        | loss                  | training rows A / B / Other   | rows   | epochs run   | best epoch   | early stopping on   | best value   | minutes   |
|:---------------------------------------------|:----------------------|:------------------------------|:-------|:-------------|:-------------|:--------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 200 / 100 / 100               | 400    | 2            | 2            | val own-class AUC   | 0.6554       | 0.3       |
| Specialist B (is it B?)                      | binary CE on output 1 | 100 / 200 / 100               | 400    | 2            | 2            | val own-class AUC   | 0.6435       | 0.3       |
| Joint baseline (all training rows, 3 labels) | 3-class cross-entropy | 200 / 200 / 200               | 600    | 2            | 2            | val macro-F1        | 0.3077       | 0.3       |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.7064       | 0.57          |
| 2       | 0.6868       | 0.6554        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.6914       | 0.6129        |
| 2       | 0.6865       | 0.6435        |

</details>

<details><summary>Joint baseline (all training rows, 3 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.1023       | 0.3036         |
| 2       | 1.0863       | 0.3077         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   | G2   | Platt [coef, intercept]   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:--------------------|:-----|:--------------------------|
| Specialist A (is it A?) | 0.6554          | 0.7191                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               | pass | 1.093, -0.649             |
| Specialist B (is it B?) | 0.6435          | 0.6833                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               | pass | 1.807, -0.628             |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads outputs 0 (A) and 1 (B) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B and p_Other = (1 − p_A)(1 − p_B) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.1667         | 0.1667                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.5              | 0.1667         | 0.1667                      | 2                |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.0 | 0.1667         | 0.1667                      | 1                |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.0 | 0.1667         | 0.2570                      | 1                |

Headline merge (best validation macro-F1): **Merged: weight average (mergekit linear)**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 1.1e-03, bf16 inference), ties: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 1.1e-03, bf16 inference), dare_ties: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 1.1e-03, bf16 inference)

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
| Specialist A (is it A?) | 0.6230          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               |
| Specialist B (is it B?) | 0.6024          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               |

3-class models. Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                               | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                                      | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                        | 0.5833     | 0.5863            | 0.5833         | 0.5823 [0.526, 0.637] | 0.7519 [0.706, 0.793] | +0.3310 [+0.269, +0.400]       | –                                 |
| CodeBERT, no fine-tuning                            | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5034 [0.453, 0.552] | -0.0846 [-0.135, -0.025]       | –                                 |
| Joint baseline (all training rows, 3 labels)        | 0.3500     | 0.4780            | 0.3500         | 0.2513 [0.203, 0.297] | 0.5892 [0.538, 0.635] | –                              | –                                 |
| Ensemble: both specialists run separately           | 0.3400     | 0.4452            | 0.3400         | 0.1806 [0.155, 0.210] | 0.5836 [0.539, 0.631] | -0.0707 [-0.113, -0.028]       | –                                 |
| Merged: weight average (mergekit linear) (headline) | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5940 [0.550, 0.641] | -0.0846 [-0.129, -0.041]       | -0.0139 [-0.035, +0.000]          |
| Merged: task arithmetic                             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5940 [0.550, 0.641] | -0.0846 [-0.129, -0.041]       | -0.0139 [-0.035, +0.000]          |
| Merged: TIES                                        | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.6099 [0.562, 0.657] | -0.0846 [-0.129, -0.041]       | -0.0139 [-0.035, +0.000]          |
| Merged: DARE-TIES                                   | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.6055 [0.558, 0.654] | -0.0846 [-0.129, -0.041]       | -0.0139 [-0.035, +0.000]          |

**G3** (headline merge at most 0.02 macro-F1 below the ensemble): Δ -0.0139 → **pass**.

What the calibration adds:

| model                                     | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:------------------------------------------|:----------------------------------------|:----------------------|
| Ensemble: both specialists run separately | 0.3095                                  | 0.1806                |
| Merged: weight average (mergekit linear)  | 0.1667                                  | 0.1667                |
| Merged: task arithmetic                   | 0.1667                                  | 0.1667                |
| Merged: TIES                              | 0.1675                                  | 0.1667                |
| Merged: DARE-TIES                         | 0.2654                                  | 0.1667                |

Per class, precision:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.3333 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                 | 0.6163 | 0.5833 | 0.5593  |
| CodeBERT, no fine-tuning                     | 0.3333 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.6250 | 0.4783 | 0.3309  |
| Ensemble: both specialists run separately    | 0.0000 | 1.0000 | 0.3356  |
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
| Joint baseline (all training rows, 3 labels) | 0.0500 | 0.1100 | 0.8900  |
| Ensemble: both specialists run separately    | 0.0000 | 0.0200 | 1.0000  |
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
| Joint baseline (all training rows, 3 labels) | 0.0926 | 0.1789 | 0.4824  |
| Ensemble: both specialists run separately    | 0.0000 | 0.0392 | 0.5025  |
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
| Joint baseline (all training rows, 3 labels) | 0.6293 | 0.5895 | 0.5486  |
| Ensemble: both specialists run separately    | 0.6250 | 0.6038 | 0.5221  |
| Merged: weight average (mergekit linear)     | 0.6179 | 0.6045 | 0.5595  |
| Merged: task arithmetic                      | 0.6179 | 0.6045 | 0.5595  |
| Merged: TIES                                 | 0.6338 | 0.6150 | 0.5809  |
| Merged: DARE-TIES                            | 0.6303 | 0.6150 | 0.5711  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Joint baseline (all training rows, 3 labels): `[[5, 3, 92], [1, 11, 88], [2, 9, 89]]`
- Ensemble: both specialists run separately: `[[0, 0, 100], [0, 2, 98], [0, 0, 100]]`
- Merged: weight average (mergekit linear): `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: task arithmetic: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: TIES: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: DARE-TIES: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 0.709   | 0.667   | 0.846       | -0.029          | 0.276               | 0.107               | 0.279                   | 0.366                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage    | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:---------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check    | 0.5       | 0.0001    | 0.0003    | 0.0005    | 0.0008      | 0                            | 0.076                    | 16.7         |
| spec_a   | 0.2       | 0.0002    | 0.0001    | 0.0002    | 0.0005      | 0                            | 0.547                    | 42.9         |
| spec_b   | 0.3       | 0.0002    | 0.0001    | 0.0002    | 0.0005      | 0                            | 0.591                    | 43.7         |
| joint    | 0.3       | 0.0002    | 0.0001    | 0.0002    | 0.0006      | 0                            | 0.619                    | 47.8         |
| merge    | 0.7       | 0.0004    | 0.0004    | 0.0006    | 0.0014      | 0                            | 0.432                    | 35.3         |
| evaluate | 8.6       | 0.0042    | 0.0044    | 0.0077    | 0.0162      | 0                            | 0.292                    | 29.3         |

