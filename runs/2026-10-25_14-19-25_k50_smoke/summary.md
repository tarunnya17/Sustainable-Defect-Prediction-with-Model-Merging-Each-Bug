# Results: `runs/2026-10-25_14-19-25_k50_smoke` (key share 50%)

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings, only the training rows differ)

Label-skewed split (`common.specialist_rows`), key share 50%: each specialist gets 50% of its own class, 50% of the other specialist's class and half of Other (stratified by bug type); the two parts don't overlap and together are the joint model's rows. Input `edit`, start `models/base` (shared 3-class head, frozen), plain cross-entropy, AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping on validation macro-F1 (patience 5), max_len 256, bf16, seed 42.

| model                              | training rows A / B / Other   | rows   | epochs run   | best epoch   | val macro-F1   | minutes   |
|:-----------------------------------|:------------------------------|:-------|:-------------|:-------------|:---------------|:----------|
| Specialist A (50% of A rows)       | 100 / 100 / 100               | 300    | 2            | 2            | 0.3841         | 0.4       |
| Specialist B (50% of B rows)       | 100 / 100 / 100               | 300    | 2            | 1            | 0.3007         | 0.3       |
| Joint baseline (all training rows) | 200 / 200 / 200               | 600    | 2            | 2            | 0.4109         | 0.3       |

<details><summary>Specialist A (50% of A rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.1161       | 0.2903         |
| 2       | 1.1066       | 0.3841         |

</details>

<details><summary>Specialist B (50% of B rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.1079       | 0.3007         |
| 2       | 1.1004       | 0.2965         |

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
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.3107         | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.5              | 0.3107         | 2                |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.0 | 0.3191         | 1                |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.0 | 0.2149         | 1                |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 1.5e-11, same predicted class on every row True (max prob diff 1.1e-04, bf16 inference), ties: max weight diff 1.5e-11, same predicted class on every row True (max prob diff 1.1e-04, bf16 inference), dare_ties: max weight diff 1.5e-11, same predicted class on every row True (max prob diff 1.1e-04, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.5    | 1.0    |
|:-------------|:-------|:-------|
| val macro-F1 | 0.3107 | 0.1667 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.3191 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.2149 |

## Test results (300 rows: A 100, B 100, Other 100)

Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the softmax probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                                | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:-----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                                       | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                         | 0.5833     | 0.5863            | 0.5833         | 0.5823 [0.526, 0.637] | 0.7519 [0.706, 0.793] | +0.2189 [+0.156, +0.289]       | –                                 |
| CodeBERT, no fine-tuning                             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5024 [0.451, 0.551] | -0.1968 [-0.251, -0.136]       | –                                 |
| Specialist A (50% of A rows)                         | 0.3933     | 0.3901            | 0.3933         | 0.3887 [0.331, 0.443] | 0.5509 [0.499, 0.602] | +0.0253 [-0.030, +0.084]       | –                                 |
| Specialist B (50% of B rows)                         | 0.3467     | 0.2307            | 0.3467         | 0.2757 [0.236, 0.316] | 0.5422 [0.493, 0.589] | -0.0877 [-0.137, -0.036]       | –                                 |
| Joint baseline (all training rows)                   | 0.3900     | 0.4411            | 0.3900         | 0.3634 [0.307, 0.413] | 0.5947 [0.545, 0.643] | –                              | –                                 |
| Ensemble of the two specialists (mean probabilities) | 0.3733     | 0.4696            | 0.3733         | 0.3079 [0.266, 0.348] | 0.5486 [0.497, 0.598] | -0.0555 [-0.107, -0.000]       | –                                 |
| Merged: weight average (mergekit linear)             | 0.3767     | 0.4720            | 0.3767         | 0.3109 [0.268, 0.354] | 0.5493 [0.497, 0.598] | -0.0526 [-0.104, +0.007]       | +0.0029 [-0.014, +0.021]          |
| Merged: task arithmetic                              | 0.3767     | 0.4720            | 0.3767         | 0.3109 [0.268, 0.354] | 0.5493 [0.497, 0.598] | -0.0526 [-0.104, +0.007]       | +0.0029 [-0.014, +0.021]          |
| Merged: TIES (headline)                              | 0.3700     | 0.4362            | 0.3700         | 0.3363 [0.277, 0.389] | 0.5557 [0.503, 0.605] | -0.0272 [-0.086, +0.035]       | +0.0283 [-0.036, +0.088]          |
| Merged: DARE-TIES                                    | 0.3300     | 0.2210            | 0.3300         | 0.1962 [0.162, 0.228] | 0.5588 [0.506, 0.609] | -0.1672 [-0.233, -0.101]       | -0.1117 [-0.168, -0.054]          |

Per class, precision:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.3333 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                         | 0.6163 | 0.5833 | 0.5593  |
| CodeBERT, no fine-tuning                             | 0.3333 | 0.0000 | 0.0000  |
| Specialist A (50% of A rows)                         | 0.4160 | 0.3778 | 0.3765  |
| Specialist B (50% of B rows)                         | 0.3411 | 0.0000 | 0.3509  |
| Joint baseline (all training rows)                   | 0.5424 | 0.4444 | 0.3366  |
| Ensemble of the two specialists (mean probabilities) | 0.3796 | 0.6667 | 0.3625  |
| Merged: weight average (mergekit linear)             | 0.3885 | 0.6667 | 0.3608  |
| Merged: task arithmetic                              | 0.3885 | 0.6667 | 0.3608  |
| Merged: TIES                                         | 0.5882 | 0.3871 | 0.3333  |
| Merged: DARE-TIES                                    | 0.0000 | 0.3298 | 0.3333  |

Per class, recall:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 1.0000 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                         | 0.5300 | 0.5600 | 0.6600  |
| CodeBERT, no fine-tuning                             | 1.0000 | 0.0000 | 0.0000  |
| Specialist A (50% of A rows)                         | 0.5200 | 0.3400 | 0.3200  |
| Specialist B (50% of B rows)                         | 0.4400 | 0.0000 | 0.6000  |
| Joint baseline (all training rows)                   | 0.3200 | 0.1600 | 0.6900  |
| Ensemble of the two specialists (mean probabilities) | 0.5200 | 0.0200 | 0.5800  |
| Merged: weight average (mergekit linear)             | 0.5400 | 0.0200 | 0.5700  |
| Merged: task arithmetic                              | 0.5400 | 0.0200 | 0.5700  |
| Merged: TIES                                         | 0.1000 | 0.4800 | 0.5300  |
| Merged: DARE-TIES                                    | 0.0000 | 0.9300 | 0.0600  |

Per class, f1:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.5000 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression                         | 0.5699 | 0.5714 | 0.6055  |
| CodeBERT, no fine-tuning                             | 0.5000 | 0.0000 | 0.0000  |
| Specialist A (50% of A rows)                         | 0.4622 | 0.3579 | 0.3459  |
| Specialist B (50% of B rows)                         | 0.3843 | 0.0000 | 0.4428  |
| Joint baseline (all training rows)                   | 0.4025 | 0.2353 | 0.4525  |
| Ensemble of the two specialists (mean probabilities) | 0.4388 | 0.0388 | 0.4462  |
| Merged: weight average (mergekit linear)             | 0.4519 | 0.0388 | 0.4419  |
| Merged: task arithmetic                              | 0.4519 | 0.0388 | 0.4419  |
| Merged: TIES                                         | 0.1709 | 0.4286 | 0.4093  |
| Merged: DARE-TIES                                    | 0.0000 | 0.4869 | 0.1017  |

Per class, auc:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                         | 0.7588 | 0.7292 | 0.7678  |
| CodeBERT, no fine-tuning                             | 0.5492 | 0.4650 | 0.4929  |
| Specialist A (50% of A rows)                         | 0.6084 | 0.5145 | 0.5297  |
| Specialist B (50% of B rows)                         | 0.5682 | 0.5566 | 0.5017  |
| Joint baseline (all training rows)                   | 0.6444 | 0.5917 | 0.5480  |
| Ensemble of the two specialists (mean probabilities) | 0.5902 | 0.5405 | 0.5151  |
| Merged: weight average (mergekit linear)             | 0.6011 | 0.5367 | 0.5102  |
| Merged: task arithmetic                              | 0.6011 | 0.5367 | 0.5102  |
| Merged: TIES                                         | 0.5977 | 0.5479 | 0.5214  |
| Merged: DARE-TIES                                    | 0.5897 | 0.5579 | 0.5287  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Specialist A (50% of A rows): `[[52, 27, 21], [34, 34, 32], [39, 29, 32]]`
- Specialist B (50% of B rows): `[[44, 0, 56], [45, 0, 55], [40, 0, 60]]`
- Joint baseline (all training rows): `[[32, 5, 63], [11, 16, 73], [16, 15, 69]]`
- Ensemble of the two specialists (mean probabilities): `[[52, 0, 48], [44, 2, 54], [41, 1, 58]]`
- Merged: weight average (mergekit linear): `[[54, 0, 46], [43, 2, 55], [42, 1, 57]]`
- Merged: task arithmetic: `[[54, 0, 46], [43, 2, 55], [42, 1, 57]]`
- Merged: TIES: `[[10, 33, 57], [3, 48, 49], [4, 43, 53]]`
- Merged: DARE-TIES: `[[0, 95, 5], [0, 93, 7], [0, 94, 6]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 0.600   | 0.492   | 0.830       | 0.182           | 0.291               | 0.224               | 0.338                   | 0.316                    |

