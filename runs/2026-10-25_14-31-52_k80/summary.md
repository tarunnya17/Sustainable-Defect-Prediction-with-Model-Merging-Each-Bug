# Results: `runs/2026-10-25_14-31-52_k80` (key share 80%)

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
| Specialist A (80% of A rows)       | 5,158 / 1,182 / 6,893         | 13,233 | 11           | 6            | 0.9721         | 6.9       |
| Specialist B (80% of B rows)       | 1,290 / 4,728 / 6,894         | 12,912 | 16           | 11           | 0.9659         | 10.4      |
| Joint baseline (all training rows) | 6,448 / 5,910 / 13,787        | 26,145 | 20           | 19           | 0.9890         | 22.5      |

<details><summary>Specialist A (80% of A rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.8278       | 0.5229         |
| 2       | 0.3123       | 0.8883         |
| 3       | 0.1191       | 0.9492         |
| 4       | 0.0599       | 0.9496         |
| 5       | 0.0391       | 0.9564         |
| 6       | 0.0258       | 0.9721         |
| 7       | 0.0196       | 0.9608         |
| 8       | 0.0149       | 0.9576         |
| 9       | 0.0123       | 0.9668         |
| 10      | 0.0096       | 0.9631         |
| 11      | 0.0112       | 0.9715         |

</details>

<details><summary>Specialist B (80% of B rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.8529       | 0.5267         |
| 2       | 0.3693       | 0.919          |
| 3       | 0.1584       | 0.9495         |
| 4       | 0.0805       | 0.959          |
| 5       | 0.0502       | 0.96           |
| 6       | 0.031        | 0.9618         |
| 7       | 0.0279       | 0.9596         |
| 8       | 0.021        | 0.9622         |
| 9       | 0.0161       | 0.9634         |
| 10      | 0.0127       | 0.9643         |
| 11      | 0.0112       | 0.9659         |
| 12      | 0.0115       | 0.9592         |
| 13      | 0.0112       | 0.9642         |
| 14      | 0.0085       | 0.9658         |
| 15      | 0.0098       | 0.962          |
| 16      | 0.0075       | 0.964          |

</details>

<details><summary>Joint baseline (all training rows): per-epoch history</summary>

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

## Merging (mergekit; settings chosen on validation macro-F1)

| method                                   | mergekit merge_method   | normalize   | chosen on validation     | val macro-F1   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:-------------------------|:---------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5        | 0.9601         | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.7               | 0.9759         | 10               |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.25 | 0.9820         | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.9, lambda 1.25 | 0.9783         | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 1.1e-02, bf16 inference), ties: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 1.1e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 1.1e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1597 | 0.5424 | 0.6512 | 0.8641 | 0.9601 | 0.9741 | 0.9759 | 0.9739 | 0.9637 | 0.9422 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.3283 | 0.8723 | 0.9534 | 0.9674 | 0.9711 | 0.9796 |
| 0.2           | 0.8100 | 0.9532 | 0.9709 | 0.9753 | 0.9796 | 0.9693 |
| 0.3           | 0.7815 | 0.9606 | 0.9768 | 0.9806 | 0.9776 | 0.9242 |
| 0.5           | 0.7333 | 0.9589 | 0.9789 | 0.9820 | 0.9693 | 0.8343 |
| 0.7           | 0.6680 | 0.9559 | 0.9735 | 0.9782 | 0.9660 | 0.8479 |
| 1.0           | 0.6352 | 0.9395 | 0.9717 | 0.9752 | 0.9754 | 0.9104 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.9558 | 0.9732 | 0.9463 | 0.8626 | 0.7271 | 0.4291 |
| 0.3           | 0.9321 | 0.9724 | 0.9678 | 0.9297 | 0.8192 | 0.5572 |
| 0.5           | 0.8592 | 0.9725 | 0.9765 | 0.9590 | 0.8885 | 0.6369 |
| 0.7           | 0.7707 | 0.9654 | 0.9748 | 0.9708 | 0.9481 | 0.7422 |
| 0.9           | 0.6642 | 0.9560 | 0.9727 | 0.9783 | 0.9665 | 0.8576 |

## Test results (7615 rows: A 1517, B 1644, Other 4454)

Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the softmax probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                                | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:-----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                                       | 0.5849     | 0.1950            | 0.3333         | 0.2460 [0.243, 0.249] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                         | 0.7136     | 0.6802            | 0.6147         | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | -0.3295 [-0.343, -0.318]       | –                                 |
| CodeBERT, no fine-tuning                             | 0.1992     | 0.0664            | 0.3333         | 0.1107 [0.107, 0.115] | 0.4918 [0.482, 0.501] | -0.8561 [-0.862, -0.850]       | –                                 |
| Specialist A (80% of A rows)                         | 0.9472     | 0.9503            | 0.9238         | 0.9340 [0.927, 0.940] | 0.9903 [0.988, 0.992] | -0.0329 [-0.039, -0.028]       | –                                 |
| Specialist B (80% of B rows)                         | 0.9555     | 0.9666            | 0.9347         | 0.9491 [0.944, 0.954] | 0.9871 [0.985, 0.989] | -0.0177 [-0.022, -0.014]       | –                                 |
| Joint baseline (all training rows)                   | 0.9708     | 0.9774            | 0.9579         | 0.9669 [0.962, 0.971] | 0.9922 [0.990, 0.994] | –                              | –                                 |
| Ensemble of the two specialists (mean probabilities) | 0.9571     | 0.9652            | 0.9373         | 0.9495 [0.944, 0.955] | 0.9934 [0.992, 0.995] | -0.0174 [-0.021, -0.014]       | –                                 |
| Merged: weight average (mergekit linear)             | 0.9476     | 0.9615            | 0.9207         | 0.9388 [0.932, 0.945] | 0.9774 [0.974, 0.980] | -0.0281 [-0.033, -0.024]       | -0.0107 [-0.015, -0.007]          |
| Merged: task arithmetic                              | 0.9578     | 0.9635            | 0.9396         | 0.9505 [0.945, 0.956] | 0.9841 [0.981, 0.987] | -0.0164 [-0.021, -0.012]       | +0.0010 [-0.003, +0.005]          |
| Merged: TIES (headline)                              | 0.9594     | 0.9667            | 0.9416         | 0.9527 [0.948, 0.958] | 0.9873 [0.985, 0.990] | -0.0141 [-0.018, -0.010]       | +0.0033 [-0.001, +0.007]          |
| Merged: DARE-TIES                                    | 0.9589     | 0.9655            | 0.9415         | 0.9521 [0.947, 0.957] | 0.9874 [0.985, 0.990] | -0.0147 [-0.019, -0.011]       | +0.0027 [-0.001, +0.007]          |

Per class, precision:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 0.5849  |
| TF-IDF + logistic regression                         | 0.6462 | 0.6520 | 0.7424  |
| CodeBERT, no fine-tuning                             | 0.1992 | 0.0000 | 0.0000  |
| Specialist A (80% of A rows)                         | 0.9377 | 0.9690 | 0.9441  |
| Specialist B (80% of B rows)                         | 0.9870 | 0.9724 | 0.9404  |
| Joint baseline (all training rows)                   | 0.9874 | 0.9833 | 0.9614  |
| Ensemble of the two specialists (mean probabilities) | 0.9744 | 0.9754 | 0.9459  |
| Merged: weight average (mergekit linear)             | 0.9882 | 0.9667 | 0.9297  |
| Merged: task arithmetic                              | 0.9807 | 0.9599 | 0.9498  |
| Merged: TIES                                         | 0.9816 | 0.9695 | 0.9491  |
| Merged: DARE-TIES                                    | 0.9816 | 0.9655 | 0.9494  |

Per class, recall:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 1.0000  |
| TF-IDF + logistic regression                         | 0.4997 | 0.4672 | 0.8774  |
| CodeBERT, no fine-tuning                             | 1.0000 | 0.0000 | 0.0000  |
| Specialist A (80% of A rows)                         | 0.9822 | 0.7993 | 0.9899  |
| Specialist B (80% of B rows)                         | 0.9539 | 0.8583 | 0.9919  |
| Joint baseline (all training rows)                   | 0.9835 | 0.8960 | 0.9942  |
| Ensemble of the two specialists (mean probabilities) | 0.9769 | 0.8425 | 0.9926  |
| Merged: weight average (mergekit linear)             | 0.9367 | 0.8309 | 0.9944  |
| Merged: task arithmetic                              | 0.9697 | 0.8589 | 0.9903  |
| Merged: TIES                                         | 0.9822 | 0.8510 | 0.9917  |
| Merged: DARE-TIES                                    | 0.9822 | 0.8516 | 0.9906  |

Per class, f1:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 0.7381  |
| TF-IDF + logistic regression                         | 0.5636 | 0.5443 | 0.8043  |
| CodeBERT, no fine-tuning                             | 0.3322 | 0.0000 | 0.0000  |
| Specialist A (80% of A rows)                         | 0.9594 | 0.8760 | 0.9665  |
| Specialist B (80% of B rows)                         | 0.9702 | 0.9118 | 0.9655  |
| Joint baseline (all training rows)                   | 0.9855 | 0.9376 | 0.9775  |
| Ensemble of the two specialists (mean probabilities) | 0.9756 | 0.9040 | 0.9687  |
| Merged: weight average (mergekit linear)             | 0.9618 | 0.8937 | 0.9609  |
| Merged: task arithmetic                              | 0.9751 | 0.9066 | 0.9697  |
| Merged: TIES                                         | 0.9819 | 0.9064 | 0.9699  |
| Merged: DARE-TIES                                    | 0.9819 | 0.9050 | 0.9696  |

Per class, auc:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                         | 0.8817 | 0.8249 | 0.8542  |
| CodeBERT, no fine-tuning                             | 0.5417 | 0.4341 | 0.4996  |
| Specialist A (80% of A rows)                         | 0.9977 | 0.9803 | 0.9927  |
| Specialist B (80% of B rows)                         | 0.9907 | 0.9833 | 0.9874  |
| Joint baseline (all training rows)                   | 0.9977 | 0.9862 | 0.9929  |
| Ensemble of the two specialists (mean probabilities) | 0.9980 | 0.9882 | 0.9940  |
| Merged: weight average (mergekit linear)             | 0.9849 | 0.9614 | 0.9858  |
| Merged: task arithmetic                              | 0.9953 | 0.9711 | 0.9857  |
| Merged: TIES                                         | 0.9951 | 0.9822 | 0.9847  |
| Merged: DARE-TIES                                    | 0.9949 | 0.9818 | 0.9854  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[1517, 0, 0], [1644, 0, 0], [4454, 0, 0]]`
- Specialist A (80% of A rows): `[[1490, 0, 27], [96, 1314, 234], [3, 42, 4409]]`
- Specialist B (80% of B rows): `[[1447, 5, 65], [18, 1411, 215], [1, 35, 4418]]`
- Joint baseline (all training rows): `[[1492, 0, 25], [18, 1473, 153], [1, 25, 4428]]`
- Ensemble of the two specialists (mean probabilities): `[[1482, 2, 33], [39, 1385, 220], [0, 33, 4421]]`
- Merged: weight average (mergekit linear): `[[1421, 22, 74], [17, 1366, 261], [0, 25, 4429]]`
- Merged: task arithmetic: `[[1471, 16, 30], [29, 1412, 203], [0, 43, 4411]]`
- Merged: TIES: `[[1490, 9, 18], [26, 1399, 219], [2, 35, 4417]]`
- Merged: DARE-TIES: `[[1490, 9, 18], [27, 1400, 217], [1, 41, 4412]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 7.993   | 9.372   | 13.169      | 0.208           | 0.296               | 0.326               | 0.401                   | 0.349                    |

