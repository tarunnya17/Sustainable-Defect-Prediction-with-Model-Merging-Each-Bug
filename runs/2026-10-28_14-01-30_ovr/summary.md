# Results: `runs/2026-10-28_14-01-30_ovr` (one-vs-rest specialists, 1 'not mine' row per own row)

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
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 1,935 / 4,513         | 12,896 | 14           | 9            | val own-class AUC   | 0.9990       | 9.8       |
| Specialist B (is it B?)                      | binary CE on output 1 | 1,883 / 5,910 / 4,027         | 11,820 | 12           | 7            | val own-class AUC   | 0.9912       | 9.2       |
| Joint baseline (all training rows, 3 labels) | 3-class cross-entropy | 6,448 / 5,910 / 13,787        | 26,145 | 20           | 19           | val macro-F1        | 0.9890       | 36.2      |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.576        | 0.9462        |
| 2       | 0.1783       | 0.9951        |
| 3       | 0.0617       | 0.9977        |
| 4       | 0.0324       | 0.998         |
| 5       | 0.021        | 0.9973        |
| 6       | 0.0179       | 0.9966        |
| 7       | 0.012        | 0.9983        |
| 8       | 0.0131       | 0.9983        |
| 9       | 0.0111       | 0.999         |
| 10      | 0.012        | 0.9967        |
| 11      | 0.0085       | 0.9977        |
| 12      | 0.0121       | 0.9959        |
| 13      | 0.0079       | 0.9965        |
| 14      | 0.009        | 0.996         |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.591        | 0.935         |
| 2       | 0.2763       | 0.9802        |
| 3       | 0.1397       | 0.9844        |
| 4       | 0.0868       | 0.9826        |
| 5       | 0.0489       | 0.9889        |
| 6       | 0.0363       | 0.9905        |
| 7       | 0.0286       | 0.9912        |
| 8       | 0.0239       | 0.9891        |
| 9       | 0.0199       | 0.9871        |
| 10      | 0.0168       | 0.9884        |
| 11      | 0.0174       | 0.9832        |
| 12      | 0.0179       | 0.9834        |

</details>

<details><summary>Joint baseline (all training rows, 3 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.7726       | 0.8598         |
| 2       | 0.1811       | 0.96           |
| 3       | 0.0751       | 0.9691         |
| 4       | 0.0432       | 0.9781         |
| 5       | 0.0247       | 0.9778         |
| 6       | 0.0202       | 0.9752         |
| 7       | 0.0156       | 0.9669         |
| 8       | 0.0138       | 0.9808         |
| 9       | 0.0118       | 0.9802         |
| 10      | 0.012        | 0.9787         |
| 11      | 0.0095       | 0.9857         |
| 12      | 0.0078       | 0.9834         |
| 13      | 0.0065       | 0.9848         |
| 14      | 0.0069       | 0.9865         |
| 15      | 0.0063       | 0.987          |
| 16      | 0.005        | 0.9877         |
| 17      | 0.0039       | 0.9873         |
| 18      | 0.0035       | 0.9889         |
| 19      | 0.0038       | 0.989          |
| 20      | 0.0035       | 0.989          |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   | G2   | Platt [coef, intercept]   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:--------------------|:-----|:--------------------------|
| Specialist A (is it A?) | 0.9990          | 0.9999                    | pass | 0.9745      | 0.9969   | 0.9856 | 0.997           | 0.021           | 0.002               | pass | 1.084, -1.903             |
| Specialist B (is it B?) | 0.9912          | 0.9967                    | pass | 0.8700      | 0.9603   | 0.9129 | 0.037           | 0.960           | 0.046               | pass | 0.670, -1.406             |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads outputs 0 (A) and 1 (B) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B and p_Other = (1 − p_A)(1 − p_B) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation     | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:-------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5        | 0.8534         | 0.6776                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.9               | 0.9499         | 0.9216                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.2, lambda 2.0  | 0.9603         | 0.9285                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.25 | 0.9541         | 0.9312                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 2.1e-01, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 2.1e-01, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 2.1e-01, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.2347 | 0.4680 | 0.6565 | 0.7630 | 0.8529 | 0.9012 | 0.9271 | 0.9365 | 0.9499 | 0.9496 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.4495 | 0.7255 | 0.8536 | 0.9056 | 0.9362 | 0.9507 |
| 0.2           | 0.6609 | 0.8377 | 0.9132 | 0.9434 | 0.9552 | 0.9603 |
| 0.3           | 0.7134 | 0.8680 | 0.9273 | 0.9485 | 0.9555 | 0.9502 |
| 0.5           | 0.7190 | 0.8807 | 0.9295 | 0.9491 | 0.9577 | 0.9207 |
| 0.7           | 0.7043 | 0.8617 | 0.9273 | 0.9449 | 0.9558 | 0.9213 |
| 1.0           | 0.6693 | 0.8272 | 0.9134 | 0.9410 | 0.9502 | 0.9454 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8266 | 0.9201 | 0.9457 | 0.9406 | 0.8732 | 0.5661 |
| 0.3           | 0.8110 | 0.9204 | 0.9462 | 0.9484 | 0.9265 | 0.7335 |
| 0.5           | 0.7685 | 0.9078 | 0.9423 | 0.9541 | 0.9483 | 0.8115 |
| 0.7           | 0.7346 | 0.8911 | 0.9365 | 0.9541 | 0.9525 | 0.8937 |
| 0.9           | 0.6903 | 0.8412 | 0.9203 | 0.9444 | 0.9541 | 0.9319 |

## Test results (7615 rows: A 1517, B 1644, Other 4454)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9974          | 0.9558      | 0.9835   | 0.9695 | 0.984           | 0.040           | 0.001               |
| Specialist B (is it B?) | 0.9691          | 0.8524      | 0.8747   | 0.8634 | 0.020           | 0.875           | 0.049               |

3-class models. Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                               | 0.5849     | 0.1950            | 0.3333         | 0.2460 [0.243, 0.249] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                 | 0.7136     | 0.6802            | 0.6147         | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | -0.3295 [-0.343, -0.318]       | –                                 |
| CodeBERT, no fine-tuning                     | 0.1992     | 0.0664            | 0.3333         | 0.1107 [0.107, 0.115] | 0.4918 [0.482, 0.501] | -0.8561 [-0.862, -0.850]       | –                                 |
| Joint baseline (all training rows, 3 labels) | 0.9708     | 0.9774            | 0.9579         | 0.9669 [0.962, 0.971] | 0.9922 [0.990, 0.994] | –                              | –                                 |
| Ensemble: both specialists run separately    | 0.9380     | 0.9270            | 0.9323         | 0.9296 [0.923, 0.935] | 0.9840 [0.982, 0.986] | -0.0373 [-0.043, -0.031]       | –                                 |
| Merged: weight average (mergekit linear)     | 0.8491     | 0.8793            | 0.7751         | 0.8138 [0.803, 0.824] | 0.9166 [0.911, 0.922] | -0.1531 [-0.163, -0.144]       | -0.1158 [-0.127, -0.106]          |
| Merged: task arithmetic                      | 0.9192     | 0.9391            | 0.8840         | 0.9078 [0.901, 0.915] | 0.9573 [0.953, 0.962] | -0.0590 [-0.065, -0.053]       | -0.0217 [-0.029, -0.015]          |
| Merged: TIES (headline)                      | 0.9221     | 0.9247            | 0.8971         | 0.9093 [0.902, 0.916] | 0.9705 [0.967, 0.974] | -0.0576 [-0.065, -0.051]       | -0.0203 [-0.028, -0.014]          |
| Merged: DARE-TIES                            | 0.9253     | 0.9418            | 0.8946         | 0.9155 [0.909, 0.922] | 0.9652 [0.961, 0.969] | -0.0513 [-0.057, -0.045]       | -0.0140 [-0.021, -0.007]          |

**G3** (headline merge at most 0.02 macro-F1 below the ensemble): Δ -0.0203 → **FAIL**.

What the calibration adds:

| model                                     | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:------------------------------------------|:----------------------------------------|:----------------------|
| Ensemble: both specialists run separately | 0.9310                                  | 0.9296                |
| Merged: weight average (mergekit linear)  | 0.6593                                  | 0.8138                |
| Merged: task arithmetic                   | 0.8762                                  | 0.9078                |
| Merged: TIES                              | 0.8641                                  | 0.9093                |
| Merged: DARE-TIES                         | 0.8789                                  | 0.9155                |

Per class, precision:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 0.5849  |
| TF-IDF + logistic regression                 | 0.6462 | 0.6520 | 0.7424  |
| CodeBERT, no fine-tuning                     | 0.1992 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9874 | 0.9833 | 0.9614  |
| Ensemble: both specialists run separately    | 0.9576 | 0.8652 | 0.9581  |
| Merged: weight average (mergekit linear)     | 0.9211 | 0.8938 | 0.8231  |
| Merged: task arithmetic                      | 0.9934 | 0.9280 | 0.8959  |
| Merged: TIES                                 | 0.9459 | 0.9098 | 0.9183  |
| Merged: DARE-TIES                            | 0.9971 | 0.9229 | 0.9054  |

Per class, recall:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 1.0000  |
| TF-IDF + logistic regression                 | 0.4997 | 0.4672 | 0.8774  |
| CodeBERT, no fine-tuning                     | 1.0000 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9835 | 0.8960 | 0.9942  |
| Ensemble: both specialists run separately    | 0.9835 | 0.8631 | 0.9502  |
| Merged: weight average (mergekit linear)     | 0.7080 | 0.6448 | 0.9726  |
| Merged: task arithmetic                      | 0.8958 | 0.7762 | 0.9800  |
| Merged: TIES                                 | 0.9334 | 0.7914 | 0.9665  |
| Merged: DARE-TIES                            | 0.9044 | 0.8011 | 0.9782  |

Per class, f1:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 0.7381  |
| TF-IDF + logistic regression                 | 0.5636 | 0.5443 | 0.8043  |
| CodeBERT, no fine-tuning                     | 0.3322 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9855 | 0.9376 | 0.9775  |
| Ensemble: both specialists run separately    | 0.9704 | 0.8642 | 0.9541  |
| Merged: weight average (mergekit linear)     | 0.8006 | 0.7491 | 0.8916  |
| Merged: task arithmetic                      | 0.9421 | 0.8453 | 0.9361  |
| Merged: TIES                                 | 0.9396 | 0.8465 | 0.9418  |
| Merged: DARE-TIES                            | 0.9485 | 0.8577 | 0.9404  |

Per class, auc:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                 | 0.8817 | 0.8249 | 0.8542  |
| CodeBERT, no fine-tuning                     | 0.5417 | 0.4341 | 0.4996  |
| Joint baseline (all training rows, 3 labels) | 0.9977 | 0.9862 | 0.9929  |
| Ensemble: both specialists run separately    | 0.9978 | 0.9698 | 0.9845  |
| Merged: weight average (mergekit linear)     | 0.9285 | 0.9165 | 0.9048  |
| Merged: task arithmetic                      | 0.9716 | 0.9461 | 0.9542  |
| Merged: TIES                                 | 0.9868 | 0.9507 | 0.9739  |
| Merged: DARE-TIES                            | 0.9766 | 0.9527 | 0.9664  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[1517, 0, 0], [1644, 0, 0], [4454, 0, 0]]`
- Joint baseline (all training rows, 3 labels): `[[1492, 0, 25], [18, 1473, 153], [1, 25, 4428]]`
- Ensemble: both specialists run separately: `[[1492, 2, 23], [63, 1419, 162], [3, 219, 4232]]`
- Merged: weight average (mergekit linear): `[[1074, 19, 424], [77, 1060, 507], [15, 107, 4332]]`
- Merged: task arithmetic: `[[1359, 10, 148], [9, 1276, 359], [0, 89, 4365]]`
- Merged: TIES: `[[1416, 9, 92], [52, 1301, 291], [29, 120, 4305]]`
- Merged: DARE-TIES: `[[1372, 13, 132], [4, 1317, 323], [0, 97, 4357]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 7.526   | 7.929   | 13.169      | 0.066           | 0.179               | 0.169               | 0.238                   | 0.375                    |

