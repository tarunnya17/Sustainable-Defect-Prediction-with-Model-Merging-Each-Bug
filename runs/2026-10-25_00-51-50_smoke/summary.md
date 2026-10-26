# Pilot results: `runs/2026-10-25_00-51-50_smoke`

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings, only the loss weights differ)

Input `edit`, start `models/base` (shared 3-class head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping on validation macro-F1 (patience 5), max_len 256, bf16, seed 42. Emphasis factor 3.0.

| model                        | loss weights A / B / Other   | epochs run   | best epoch   | val macro-F1   | minutes   |
|:-----------------------------|:-----------------------------|:-------------|:-------------|:---------------|:----------|
| Specialist A (A weighted ×3) | 1.800 / 0.600 / 0.600        | 2            | 1            | 0.1667         | 0.2       |
| Specialist B (B weighted ×3) | 0.600 / 1.800 / 0.600        | 2            | 1            | 0.1667         | 0.2       |
| Joint baseline (unweighted)  | 1.000 / 1.000 / 1.000        | 2            | 2            | 0.3897         | 0.2       |

<details><summary>Specialist A (A weighted ×3): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.9722       | 0.1667         |
| 2       | 0.9328       | 0.1667         |

</details>

<details><summary>Specialist B (B weighted ×3): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.0416       | 0.1667         |
| 2       | 0.947        | 0.1667         |

</details>

<details><summary>Joint baseline (unweighted): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.1036       | 0.2533         |
| 2       | 1.0905       | 0.3897         |

</details>

## Merging (mergekit; settings chosen on validation macro-F1)

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.2117         | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.5              | 0.2117         | 2                |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.0 | 0.1667         | 1                |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.0 | 0.1667         | 1                |

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta same predictions True (max prob diff 0.0e+00), ties same predictions True (max prob diff 0.0e+00), dare_ties same predictions True (max prob diff 0.0e+00)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.5    | 1.0    |
|:-------------|:-------|:-------|
| val macro-F1 | 0.2117 | 0.1667 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.1667 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.1667 |

## Test results (300 rows: A 100, B 100, Other 100)

Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the softmax probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                    | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:-----------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| Majority class                           | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5000 [0.500, 0.500] | –                              |
| TF-IDF + logistic regression             | 0.5833     | 0.5863            | 0.5833         | 0.5823 [0.526, 0.637] | 0.7519 [0.706, 0.793] | +0.2112 [+0.148, +0.281]       |
| CodeBERT, no fine-tuning                 | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.5024 [0.451, 0.551] | -0.2044 [-0.261, -0.144]       |
| Specialist A (A weighted ×3)             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.187] | 0.6276 [0.581, 0.673] | -0.2044 [-0.261, -0.144]       |
| Specialist B (B weighted ×3)             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.188] | 0.4826 [0.434, 0.527] | -0.2044 [-0.262, -0.142]       |
| Joint baseline (unweighted)              | 0.4000     | 0.4503            | 0.4000         | 0.3711 [0.315, 0.423] | 0.5934 [0.544, 0.643] | –                              |
| Merged: weight average (mergekit linear) | 0.3333     | 0.1845            | 0.3333         | 0.1851 [0.156, 0.215] | 0.5602 [0.514, 0.606] | -0.1860 [-0.239, -0.127]       |
| Merged: task arithmetic                  | 0.3333     | 0.1845            | 0.3333         | 0.1851 [0.156, 0.215] | 0.5602 [0.514, 0.606] | -0.1860 [-0.239, -0.127]       |
| Merged: TIES                             | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.188] | 0.5498 [0.499, 0.595] | -0.2044 [-0.262, -0.142]       |
| Merged: DARE-TIES                        | 0.3333     | 0.1111            | 0.3333         | 0.1667 [0.146, 0.188] | 0.5665 [0.517, 0.613] | -0.2044 [-0.262, -0.142]       |

Per class, precision:

| model                                    | A      | B      | Other   |
|:-----------------------------------------|:-------|:-------|:--------|
| Majority class                           | 0.3333 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression             | 0.6163 | 0.5833 | 0.5593  |
| CodeBERT, no fine-tuning                 | 0.3333 | 0.0000 | 0.0000  |
| Specialist A (A weighted ×3)             | 0.3333 | 0.0000 | 0.0000  |
| Specialist B (B weighted ×3)             | 0.0000 | 0.3333 | 0.0000  |
| Joint baseline (unweighted)              | 0.5323 | 0.4706 | 0.3480  |
| Merged: weight average (mergekit linear) | 0.3392 | 0.2143 | 0.0000  |
| Merged: task arithmetic                  | 0.3392 | 0.2143 | 0.0000  |
| Merged: TIES                             | 0.0000 | 0.3333 | 0.0000  |
| Merged: DARE-TIES                        | 0.0000 | 0.3333 | 0.0000  |

Per class, recall:

| model                                    | A      | B      | Other   |
|:-----------------------------------------|:-------|:-------|:--------|
| Majority class                           | 1.0000 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression             | 0.5300 | 0.5600 | 0.6600  |
| CodeBERT, no fine-tuning                 | 1.0000 | 0.0000 | 0.0000  |
| Specialist A (A weighted ×3)             | 1.0000 | 0.0000 | 0.0000  |
| Specialist B (B weighted ×3)             | 0.0000 | 1.0000 | 0.0000  |
| Joint baseline (unweighted)              | 0.3300 | 0.1600 | 0.7100  |
| Merged: weight average (mergekit linear) | 0.9700 | 0.0300 | 0.0000  |
| Merged: task arithmetic                  | 0.9700 | 0.0300 | 0.0000  |
| Merged: TIES                             | 0.0000 | 1.0000 | 0.0000  |
| Merged: DARE-TIES                        | 0.0000 | 1.0000 | 0.0000  |

Per class, f1:

| model                                    | A      | B      | Other   |
|:-----------------------------------------|:-------|:-------|:--------|
| Majority class                           | 0.5000 | 0.0000 | 0.0000  |
| TF-IDF + logistic regression             | 0.5699 | 0.5714 | 0.6055  |
| CodeBERT, no fine-tuning                 | 0.5000 | 0.0000 | 0.0000  |
| Specialist A (A weighted ×3)             | 0.5000 | 0.0000 | 0.0000  |
| Specialist B (B weighted ×3)             | 0.0000 | 0.5000 | 0.0000  |
| Joint baseline (unweighted)              | 0.4074 | 0.2388 | 0.4671  |
| Merged: weight average (mergekit linear) | 0.5026 | 0.0526 | 0.0000  |
| Merged: task arithmetic                  | 0.5026 | 0.0526 | 0.0000  |
| Merged: TIES                             | 0.0000 | 0.5000 | 0.0000  |
| Merged: DARE-TIES                        | 0.0000 | 0.5000 | 0.0000  |

Per class, auc:

| model                                    | A      | B      | Other   |
|:-----------------------------------------|:-------|:-------|:--------|
| Majority class                           | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression             | 0.7588 | 0.7292 | 0.7678  |
| CodeBERT, no fine-tuning                 | 0.5492 | 0.4650 | 0.4929  |
| Specialist A (A weighted ×3)             | 0.6823 | 0.6330 | 0.5675  |
| Specialist B (B weighted ×3)             | 0.4327 | 0.4501 | 0.5649  |
| Joint baseline (unweighted)              | 0.6376 | 0.5886 | 0.5541  |
| Merged: weight average (mergekit linear) | 0.6345 | 0.4888 | 0.5573  |
| Merged: task arithmetic                  | 0.6345 | 0.4888 | 0.5574  |
| Merged: TIES                             | 0.5786 | 0.4880 | 0.5828  |
| Merged: DARE-TIES                        | 0.5996 | 0.5115 | 0.5884  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Specialist A (A weighted ×3): `[[100, 0, 0], [100, 0, 0], [100, 0, 0]]`
- Specialist B (B weighted ×3): `[[0, 100, 0], [0, 100, 0], [0, 100, 0]]`
- Joint baseline (unweighted): `[[33, 5, 62], [13, 16, 71], [16, 13, 71]]`
- Merged: weight average (mergekit linear): `[[97, 3, 0], [97, 3, 0], [92, 8, 0]]`
- Merged: task arithmetic: `[[97, 3, 0], [97, 3, 0], [92, 8, 0]]`
- Merged: TIES: `[[0, 100, 0], [0, 100, 0], [0, 100, 0]]`
- Merged: DARE-TIES: `[[0, 100, 0], [0, 100, 0], [0, 100, 0]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 0.842   | 0.982   | 0.831       | 0.003           | 0.393               | 0.543               | 0.667                   | 0.339                    |

