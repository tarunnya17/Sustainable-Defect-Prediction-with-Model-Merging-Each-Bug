# Results: `runs/2026-10-25_15-35-40_k50` (key share 50%)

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
| Specialist A (50% of A rows)       | 3,224 / 2,955 / 6,893         | 13,072 | 20           | 20           | 0.9779         | 12.5      |
| Specialist B (50% of B rows)       | 3,224 / 2,955 / 6,894         | 13,073 | 20           | 18           | 0.9797         | 12.5      |
| Joint baseline (all training rows) | 6,448 / 5,910 / 13,787        | 26,145 | 20           | 19           | 0.9890         | 23.7      |

<details><summary>Specialist A (50% of A rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.9222       | 0.7612         |
| 2       | 0.332        | 0.9315         |
| 3       | 0.134        | 0.9596         |
| 4       | 0.0683       | 0.9687         |
| 5       | 0.0491       | 0.9713         |
| 6       | 0.0366       | 0.9708         |
| 7       | 0.0225       | 0.9691         |
| 8       | 0.0195       | 0.9733         |
| 9       | 0.0154       | 0.9688         |
| 10      | 0.0165       | 0.9716         |
| 11      | 0.0077       | 0.971          |
| 12      | 0.011        | 0.9757         |
| 13      | 0.0095       | 0.9747         |
| 14      | 0.0075       | 0.9711         |
| 15      | 0.0067       | 0.9759         |
| 16      | 0.0061       | 0.9747         |
| 17      | 0.0052       | 0.9752         |
| 18      | 0.0059       | 0.9765         |
| 19      | 0.0044       | 0.9761         |
| 20      | 0.0069       | 0.9779         |

</details>

<details><summary>Specialist B (50% of B rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.9275       | 0.7711         |
| 2       | 0.323        | 0.9419         |
| 3       | 0.1252       | 0.9553         |
| 4       | 0.0688       | 0.9568         |
| 5       | 0.0428       | 0.9702         |
| 6       | 0.0345       | 0.971          |
| 7       | 0.0197       | 0.9689         |
| 8       | 0.0157       | 0.9729         |
| 9       | 0.0165       | 0.9779         |
| 10      | 0.0119       | 0.9766         |
| 11      | 0.0087       | 0.9768         |
| 12      | 0.0091       | 0.9688         |
| 13      | 0.0074       | 0.9783         |
| 14      | 0.008        | 0.9726         |
| 15      | 0.0061       | 0.9726         |
| 16      | 0.0052       | 0.9745         |
| 17      | 0.0083       | 0.9733         |
| 18      | 0.0044       | 0.9797         |
| 19      | 0.005        | 0.9763         |
| 20      | 0.0051       | 0.974          |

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
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5        | 0.9773         | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.9               | 0.9835         | 10               |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.25 | 0.9837         | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.3, lambda 1.0  | 0.9847         | 30               |

Headline merge (best validation macro-F1): **Merged: DARE-TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 1.9e-09, same predicted class on every row True (max prob diff 6.1e-02, bf16 inference), ties: max weight diff 1.9e-09, same predicted class on every row True (max prob diff 6.1e-02, bf16 inference), dare_ties: max weight diff 1.9e-09, same predicted class on every row True (max prob diff 6.1e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1392 | 0.6648 | 0.9210 | 0.9724 | 0.9773 | 0.9809 | 0.9817 | 0.9824 | 0.9835 | 0.9830 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.3011 | 0.8873 | 0.9626 | 0.9678 | 0.9685 | 0.9739 |
| 0.2           | 0.8478 | 0.9670 | 0.9708 | 0.9758 | 0.9776 | 0.9792 |
| 0.3           | 0.9242 | 0.9718 | 0.9763 | 0.9808 | 0.9817 | 0.9751 |
| 0.5           | 0.9403 | 0.9753 | 0.9800 | 0.9837 | 0.9837 | 0.9680 |
| 0.7           | 0.9253 | 0.9754 | 0.9802 | 0.9831 | 0.9834 | 0.9728 |
| 1.0           | 0.8819 | 0.9738 | 0.9797 | 0.9823 | 0.9829 | 0.9779 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.9767 | 0.9823 | 0.9820 | 0.9727 | 0.9163 | 0.4485 |
| 0.3           | 0.9747 | 0.9782 | 0.9847 | 0.9780 | 0.9571 | 0.6731 |
| 0.5           | 0.9725 | 0.9799 | 0.9842 | 0.9825 | 0.9770 | 0.8483 |
| 0.7           | 0.9648 | 0.9777 | 0.9825 | 0.9837 | 0.9803 | 0.9427 |
| 0.9           | 0.9252 | 0.9758 | 0.9802 | 0.9829 | 0.9844 | 0.9754 |

## Test results (7615 rows: A 1517, B 1644, Other 4454)

Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the softmax probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                                | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:-----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                                       | 0.5849     | 0.1950            | 0.3333         | 0.2460 [0.243, 0.249] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                         | 0.7136     | 0.6802            | 0.6147         | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | -0.3295 [-0.343, -0.318]       | –                                 |
| CodeBERT, no fine-tuning                             | 0.1992     | 0.0664            | 0.3333         | 0.1107 [0.107, 0.115] | 0.4918 [0.482, 0.501] | -0.8561 [-0.862, -0.850]       | –                                 |
| Specialist A (50% of A rows)                         | 0.9572     | 0.9643            | 0.9366         | 0.9484 [0.943, 0.954] | 0.9885 [0.986, 0.991] | -0.0185 [-0.023, -0.014]       | –                                 |
| Specialist B (50% of B rows)                         | 0.9661     | 0.9713            | 0.9528         | 0.9614 [0.956, 0.966] | 0.9857 [0.983, 0.988] | -0.0055 [-0.009, -0.002]       | –                                 |
| Joint baseline (all training rows)                   | 0.9708     | 0.9774            | 0.9579         | 0.9669 [0.962, 0.971] | 0.9922 [0.990, 0.994] | –                              | –                                 |
| Ensemble of the two specialists (mean probabilities) | 0.9674     | 0.9719            | 0.9527         | 0.9614 [0.956, 0.966] | 0.9923 [0.991, 0.994] | -0.0055 [-0.009, -0.002]       | –                                 |
| Merged: weight average (mergekit linear)             | 0.9639     | 0.9708            | 0.9469         | 0.9577 [0.952, 0.962] | 0.9920 [0.990, 0.994] | -0.0092 [-0.013, -0.006]       | -0.0037 [-0.006, -0.001]          |
| Merged: task arithmetic                              | 0.9733     | 0.9782            | 0.9629         | 0.9701 [0.966, 0.974] | 0.9816 [0.979, 0.985] | +0.0032 [-0.001, +0.007]       | +0.0087 [+0.005, +0.013]          |
| Merged: TIES                                         | 0.9739     | 0.9780            | 0.9630         | 0.9700 [0.966, 0.974] | 0.9882 [0.986, 0.990] | +0.0031 [+0.000, +0.006]       | +0.0086 [+0.005, +0.012]          |
| Merged: DARE-TIES (headline)                         | 0.9716     | 0.9756            | 0.9609         | 0.9677 [0.963, 0.972] | 0.9905 [0.988, 0.993] | +0.0008 [-0.003, +0.004]       | +0.0063 [+0.003, +0.010]          |

Per class, precision:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 0.5849  |
| TF-IDF + logistic regression                         | 0.6462 | 0.6520 | 0.7424  |
| CodeBERT, no fine-tuning                             | 0.1992 | 0.0000 | 0.0000  |
| Specialist A (50% of A rows)                         | 0.9642 | 0.9808 | 0.9478  |
| Specialist B (50% of B rows)                         | 0.9854 | 0.9701 | 0.9585  |
| Joint baseline (all training rows)                   | 0.9874 | 0.9833 | 0.9614  |
| Ensemble of the two specialists (mean probabilities) | 0.9751 | 0.9798 | 0.9609  |
| Merged: weight average (mergekit linear)             | 0.9769 | 0.9815 | 0.9541  |
| Merged: task arithmetic                              | 0.9927 | 0.9758 | 0.9661  |
| Merged: TIES                                         | 0.9869 | 0.9796 | 0.9676  |
| Merged: DARE-TIES                                    | 0.9869 | 0.9743 | 0.9657  |

Per class, recall:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 1.0000  |
| TF-IDF + logistic regression                         | 0.4997 | 0.4672 | 0.8774  |
| CodeBERT, no fine-tuning                             | 1.0000 | 0.0000 | 0.0000  |
| Specialist A (50% of A rows)                         | 0.9776 | 0.8382 | 0.9942  |
| Specialist B (50% of B rows)                         | 0.9796 | 0.8887 | 0.9901  |
| Joint baseline (all training rows)                   | 0.9835 | 0.8960 | 0.9942  |
| Ensemble of the two specialists (mean probabilities) | 0.9802 | 0.8838 | 0.9939  |
| Merged: weight average (mergekit linear)             | 0.9756 | 0.8710 | 0.9942  |
| Merged: task arithmetic                              | 0.9888 | 0.9075 | 0.9924  |
| Merged: TIES                                         | 0.9908 | 0.9045 | 0.9937  |
| Merged: DARE-TIES                                    | 0.9921 | 0.8990 | 0.9915  |

Per class, f1:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 0.7381  |
| TF-IDF + logistic regression                         | 0.5636 | 0.5443 | 0.8043  |
| CodeBERT, no fine-tuning                             | 0.3322 | 0.0000 | 0.0000  |
| Specialist A (50% of A rows)                         | 0.9709 | 0.9039 | 0.9704  |
| Specialist B (50% of B rows)                         | 0.9825 | 0.9276 | 0.9740  |
| Joint baseline (all training rows)                   | 0.9855 | 0.9376 | 0.9775  |
| Ensemble of the two specialists (mean probabilities) | 0.9776 | 0.9293 | 0.9772  |
| Merged: weight average (mergekit linear)             | 0.9763 | 0.9230 | 0.9737  |
| Merged: task arithmetic                              | 0.9908 | 0.9404 | 0.9791  |
| Merged: TIES                                         | 0.9888 | 0.9405 | 0.9805  |
| Merged: DARE-TIES                                    | 0.9895 | 0.9351 | 0.9784  |

Per class, auc:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                         | 0.8817 | 0.8249 | 0.8542  |
| CodeBERT, no fine-tuning                             | 0.5417 | 0.4341 | 0.4996  |
| Specialist A (50% of A rows)                         | 0.9977 | 0.9795 | 0.9883  |
| Specialist B (50% of B rows)                         | 0.9978 | 0.9747 | 0.9845  |
| Joint baseline (all training rows)                   | 0.9977 | 0.9862 | 0.9929  |
| Ensemble of the two specialists (mean probabilities) | 0.9978 | 0.9880 | 0.9910  |
| Merged: weight average (mergekit linear)             | 0.9976 | 0.9881 | 0.9903  |
| Merged: task arithmetic                              | 0.9979 | 0.9791 | 0.9679  |
| Merged: TIES                                         | 0.9986 | 0.9843 | 0.9816  |
| Merged: DARE-TIES                                    | 0.9973 | 0.9845 | 0.9897  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[1517, 0, 0], [1644, 0, 0], [4454, 0, 0]]`
- Specialist A (50% of A rows): `[[1483, 1, 33], [55, 1378, 211], [0, 26, 4428]]`
- Specialist B (50% of B rows): `[[1486, 2, 29], [21, 1461, 162], [1, 43, 4410]]`
- Joint baseline (all training rows): `[[1492, 0, 25], [18, 1473, 153], [1, 25, 4428]]`
- Ensemble of the two specialists (mean probabilities): `[[1487, 3, 27], [38, 1453, 153], [0, 27, 4427]]`
- Merged: weight average (mergekit linear): `[[1480, 1, 36], [35, 1432, 177], [0, 26, 4428]]`
- Merged: task arithmetic: `[[1500, 3, 14], [11, 1492, 141], [0, 34, 4420]]`
- Merged: TIES: `[[1503, 3, 11], [20, 1487, 137], [0, 28, 4426]]`
- Merged: DARE-TIES: `[[1505, 3, 9], [18, 1478, 148], [2, 36, 4416]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 9.617   | 9.758   | 13.169      | 0.401           | 0.434               | 0.414               | 0.506                   | 0.303                    |

