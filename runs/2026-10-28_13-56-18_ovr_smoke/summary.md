# Results: `runs/2026-10-28_13-56-18_ovr_smoke` (one-vs-rest specialists, 1 'not mine' row per own row)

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
| Specialist A (is it A?)                      | binary CE on output 0 | 200 / 100 / 100               | 400    | 2            | 2            | val own-class AUC   | 0.6422       | 0.2       |
| Specialist B (is it B?)                      | binary CE on output 1 | 100 / 200 / 100               | 400    | 2            | 2            | val own-class AUC   | 0.6107       | 0.2       |
| Joint baseline (all training rows, 3 labels) | 3-class cross-entropy | 200 / 200 / 200               | 600    | 2            | 2            | val macro-F1        | 0.4109       | 0.2       |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.6991       | 0.5801        |
| 2       | 0.6872       | 0.6422        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.6991       | 0.5798        |
| 2       | 0.6817       | 0.6107        |

</details>

<details><summary>Joint baseline (all training rows, 3 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.1036       | 0.3008         |
| 2       | 1.0895       | 0.4109         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   | G2   | Platt [coef, intercept]   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:--------------------|:-----|:--------------------------|
| Specialist A (is it A?) | 0.6422          | 0.7012                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               | pass | 1.094, -0.693             |
| Specialist B (is it B?) | 0.6107          | 0.6726                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               | pass | 1.340, -0.681             |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads outputs 0 (A) and 1 (B) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B and p_Other = (1 − p_A)(1 − p_B) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.1667         | 0.1667                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.5              | 0.1667         | 0.1667                      | 2                |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.0 | 0.1667         | 0.1667                      | 1                |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.0 | 0.1667         | 0.1942                      | 1                |

Headline merge (best validation macro-F1): **Merged: weight average (mergekit linear)**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 7.3e-04, bf16 inference), ties: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 7.3e-04, bf16 inference), dare_ties: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 7.3e-04, bf16 inference)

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
| Specialist A (is it A?) | 0.6167          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               |
| Specialist B (is it B?) | 0.5932          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000               |

3-class models. Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                               | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                                      | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                        | 0.5833     | 0.5863            | 0.5833         | 0.5823 [0.526, 0.637] | 0.7519 [0.706, 0.793] | +0.2189 [+0.156, +0.289]       | –                                 |
| CodeBERT, no fine-tuning                            | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5024 [0.451, 0.551] | -0.1968 [-0.251, -0.136]       | –                                 |
| Joint baseline (all training rows, 3 labels)        | 0.3900     | 0.4411            | 0.3900         | 0.3634 [0.307, 0.413] | 0.5947 [0.545, 0.643] | –                              | –                                 |
| Ensemble: both specialists run separately           | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5829 [0.537, 0.629] | -0.1968 [-0.248, -0.140]       | –                                 |
| Merged: weight average (mergekit linear) (headline) | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5940 [0.550, 0.643] | -0.1968 [-0.248, -0.140]       | +0.0000 [+0.000, +0.000]          |
| Merged: task arithmetic                             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.5940 [0.550, 0.643] | -0.1968 [-0.248, -0.140]       | +0.0000 [+0.000, +0.000]          |
| Merged: TIES                                        | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.6167 [0.575, 0.663] | -0.1968 [-0.248, -0.140]       | +0.0000 [+0.000, +0.000]          |
| Merged: DARE-TIES                                   | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.144, 0.186] | 0.6151 [0.572, 0.662] | -0.1968 [-0.248, -0.140]       | +0.0000 [+0.000, +0.000]          |

**G3** (headline merge at most 0.02 macro-F1 below the ensemble): Δ +0.0000 → **pass**.

What the calibration adds:

| model                                     | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:------------------------------------------|:----------------------------------------|:----------------------|
| Ensemble: both specialists run separately | 0.3012                                  | 0.1667                |
| Merged: weight average (mergekit linear)  | 0.1667                                  | 0.1667                |
| Merged: task arithmetic                   | 0.1667                                  | 0.1667                |
| Merged: TIES                              | 0.1667                                  | 0.1667                |
| Merged: DARE-TIES                         | 0.1950                                  | 0.1667                |

Per class, precision:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.3333 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                 | 0.6163 | 0.5833 | 0.5593  |
| CodeBERT, no fine-tuning                     | 0.3333 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.5424 | 0.4444 | 0.3366  |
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
| Joint baseline (all training rows, 3 labels) | 0.3200 | 0.1600 | 0.6900  |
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
| Joint baseline (all training rows, 3 labels) | 0.4025 | 0.2353 | 0.4525  |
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
| CodeBERT, no fine-tuning                     | 0.5492 | 0.4650 | 0.4929  |
| Joint baseline (all training rows, 3 labels) | 0.6444 | 0.5917 | 0.5480  |
| Ensemble: both specialists run separately    | 0.6185 | 0.5934 | 0.5369  |
| Merged: weight average (mergekit linear)     | 0.6196 | 0.6029 | 0.5594  |
| Merged: task arithmetic                      | 0.6196 | 0.6029 | 0.5594  |
| Merged: TIES                                 | 0.6433 | 0.6132 | 0.5935  |
| Merged: DARE-TIES                            | 0.6417 | 0.6133 | 0.5903  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Joint baseline (all training rows, 3 labels): `[[32, 5, 63], [11, 16, 73], [16, 15, 69]]`
- Ensemble: both specialists run separately: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: weight average (mergekit linear): `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: task arithmetic: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: TIES: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`
- Merged: DARE-TIES: `[[0, 0, 100], [0, 0, 100], [0, 0, 100]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 0.692   | 0.662   | 0.830       | -0.045          | 0.226               | 0.128               | 0.258                   | 0.370                    |

