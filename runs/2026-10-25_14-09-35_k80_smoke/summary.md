# Results: `runs/2026-10-25_14-09-35_k80_smoke` (key share 80%)

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings, only the training rows differ)

Label-skewed split (`common.specialist_rows`), key share 80%: each specialist gets 80% of its own class, 20% of the other specialist's class and half of Other (stratified by bug type); the two parts don't overlap and together are the joint model's rows. Input `edit`, start `models/base` (shared 3-class head, frozen), plain cross-entropy, AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping on validation macro-F1 (patience 5), max_len 256, bf16, seed 42.

| model                              | training rows A / B / Other   | rows   | epochs run   | best epoch   | val macro-F1   | minutes   |
|:-----------------------------------|:------------------------------|:-------|:-------------|:-------------|:---------------|:----------|
| Specialist A (80% of A rows)       | 160 / 40 / 100                | 300    | 2            | 1            | 0.1667         | 0.2       |
| Specialist B (80% of B rows)       | 40 / 160 / 100                | 300    | 2            | 1            | 0.1667         | 0.2       |
| Joint baseline (all training rows) | 200 / 200 / 200               | 600    | 2            | 2            | 0.4109         | 0.4       |

<details><summary>Specialist A (80% of A rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.0027       | 0.1667         |
| 2       | 0.9687       | 0.1667         |

</details>

<details><summary>Specialist B (80% of B rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.1122       | 0.1667         |
| 2       | 0.9921       | 0.1667         |

</details>

<details><summary>Joint baseline (all training rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.1036       | 0.3008         |
| 2       | 1.0895       | 0.4109         |

</details>

## Merging (mergekit; settings chosen on validation macro-F1)

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.1667         | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 1.0              | 0.2923         | 2                |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.0 | 0.1667         | 1                |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.0 | 0.1873         | 1                |

Headline merge (best validation macro-F1): **Merged: task arithmetic**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 1.5e-11, same predicted class on every row True (max prob diff 0.0e+00, bf16 inference), ties: max weight diff 1.5e-11, same predicted class on every row True (max prob diff 0.0e+00, bf16 inference), dare_ties: max weight diff 1.5e-11, same predicted class on every row True (max prob diff 0.0e+00, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.5    | 1.0    |
|:-------------|:-------|:-------|
| val macro-F1 | 0.1667 | 0.2923 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.1667 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.1873 |

## Test results (300 rows: A 100, B 100, Other 100)

Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the softmax probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                                | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:-----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                                       | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                         | 0.5833     | 0.5863            | 0.5833         | 0.5823 [0.526, 0.637] | 0.7519 [0.706, 0.793] | +0.2189 [+0.156, +0.289]       | –                                 |
| CodeBERT, no fine-tuning                             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5024 [0.451, 0.551] | -0.1968 [-0.251, -0.136]       | –                                 |
| Specialist A (80% of A rows)                         | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.6147 [0.570, 0.658] | -0.1968 [-0.251, -0.136]       | –                                 |
| Specialist B (80% of B rows)                         | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.188] | 0.4362 [0.388, 0.481] | -0.1968 [-0.252, -0.135]       | –                                 |
| Joint baseline (all training rows)                   | 0.3900     | 0.4411            | 0.3900         | 0.3634 [0.307, 0.413] | 0.5947 [0.545, 0.643] | –                              | –                                 |
| Ensemble of the two specialists (mean probabilities) | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5562 [0.505, 0.605] | -0.1968 [-0.251, -0.136]       | –                                 |
| Merged: weight average (mergekit linear)             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5456 [0.496, 0.597] | -0.1968 [-0.251, -0.136]       | +0.0000 [+0.000, +0.000]          |
| Merged: task arithmetic (headline)                   | 0.4033     | 0.4531            | 0.4033         | 0.3249 [0.282, 0.367] | 0.5615 [0.514, 0.609] | -0.0385 [-0.087, +0.014]       | +0.1582 [+0.114, +0.202]          |
| Merged: TIES                                         | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.188] | 0.4921 [0.444, 0.539] | -0.1968 [-0.252, -0.135]       | +0.0000 [-0.036, +0.036]          |
| Merged: DARE-TIES                                    | 0.3300     | 0.2286            | 0.3300         | 0.1916 [0.159, 0.223] | 0.5202 [0.472, 0.567] | -0.1718 [-0.236, -0.104]       | +0.0249 [-0.020, +0.068]          |

Per class, precision:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.3333 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                         | 0.6163 | 0.5833 | 0.5593  |
| CodeBERT, no fine-tuning                             | 0.3333 | 0.0000 | 0.0000  |
| Specialist A (80% of A rows)                         | 0.3333 | 0.0000 | 0.0000  |
| Specialist B (80% of B rows)                         | 0.0000 | 0.3333 | 0.0000  |
| Joint baseline (all training rows)                   | 0.5424 | 0.4444 | 0.3366  |
| Ensemble of the two specialists (mean probabilities) | 0.3333 | 0.0000 | 0.0000  |
| Merged: weight average (mergekit linear)             | 0.3333 | 0.0000 | 0.0000  |
| Merged: task arithmetic                              | 0.4943 | 0.5000 | 0.3649  |
| Merged: TIES                                         | 0.0000 | 0.3333 | 0.0000  |
| Merged: DARE-TIES                                    | 0.0000 | 0.3287 | 0.3571  |

Per class, recall:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 1.0000 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                         | 0.5300 | 0.5600 | 0.6600  |
| CodeBERT, no fine-tuning                             | 1.0000 | 0.0000 | 0.0000  |
| Specialist A (80% of A rows)                         | 1.0000 | 0.0000 | 0.0000  |
| Specialist B (80% of B rows)                         | 0.0000 | 1.0000 | 0.0000  |
| Joint baseline (all training rows)                   | 0.3200 | 0.1600 | 0.6900  |
| Ensemble of the two specialists (mean probabilities) | 1.0000 | 0.0000 | 0.0000  |
| Merged: weight average (mergekit linear)             | 1.0000 | 0.0000 | 0.0000  |
| Merged: task arithmetic                              | 0.4300 | 0.0100 | 0.7700  |
| Merged: TIES                                         | 0.0000 | 1.0000 | 0.0000  |
| Merged: DARE-TIES                                    | 0.0000 | 0.9400 | 0.0500  |

Per class, f1:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.5000 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                         | 0.5699 | 0.5714 | 0.6055  |
| CodeBERT, no fine-tuning                             | 0.5000 | 0.0000 | 0.0000  |
| Specialist A (80% of A rows)                         | 0.5000 | 0.0000 | 0.0000  |
| Specialist B (80% of B rows)                         | 0.0000 | 0.5000 | 0.0000  |
| Joint baseline (all training rows)                   | 0.4025 | 0.2353 | 0.4525  |
| Ensemble of the two specialists (mean probabilities) | 0.5000 | 0.0000 | 0.0000  |
| Merged: weight average (mergekit linear)             | 0.5000 | 0.0000 | 0.0000  |
| Merged: task arithmetic                              | 0.4599 | 0.0196 | 0.4952  |
| Merged: TIES                                         | 0.0000 | 0.5000 | 0.0000  |
| Merged: DARE-TIES                                    | 0.0000 | 0.4870 | 0.0877  |

Per class, auc:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                         | 0.7588 | 0.7292 | 0.7678  |
| CodeBERT, no fine-tuning                             | 0.5492 | 0.4650 | 0.4929  |
| Specialist A (80% of A rows)                         | 0.6750 | 0.6003 | 0.5689  |
| Specialist B (80% of B rows)                         | 0.4344 | 0.4134 | 0.4609  |
| Joint baseline (all training rows)                   | 0.6444 | 0.5917 | 0.5480  |
| Ensemble of the two specialists (mean probabilities) | 0.6369 | 0.4979 | 0.5338  |
| Merged: weight average (mergekit linear)             | 0.6038 | 0.4994 | 0.5336  |
| Merged: task arithmetic                              | 0.6132 | 0.5204 | 0.5508  |
| Merged: TIES                                         | 0.5057 | 0.4555 | 0.5151  |
| Merged: DARE-TIES                                    | 0.5496 | 0.4778 | 0.5331  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Specialist A (80% of A rows): `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Specialist B (80% of B rows): `[[0, 100, 0], [0, 100, 0], [0, 100, 0]]`
- Joint baseline (all training rows): `[[32, 5, 63], [11, 16, 73], [16, 15, 69]]`
- Ensemble of the two specialists (mean probabilities): `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Merged: weight average (mergekit linear): `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Merged: task arithmetic: `[[43, 1, 56], [21, 1, 78], [23, 0, 77]]`
- Merged: TIES: `[[0, 100, 0], [0, 100, 0], [0, 100, 0]]`
- Merged: DARE-TIES: `[[0, 97, 3], [0, 94, 6], [0, 95, 5]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 0.551   | 0.681   | 0.830       | -0.423          | -0.041              | 0.291               | 0.262                   | 0.450                    |

