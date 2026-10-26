# Results: `runs/2026-10-26_10-11-03_k95` (key share 95%)

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings, only the training rows differ)

Label-skewed split (`common.specialist_rows`), key share 95%: each specialist gets 95% of its own class, 5% of the other specialist's class and half of Other (stratified by bug type); the two parts don't overlap and together are the joint model's rows. Input `edit`, start `models/base` (shared 3-class head, frozen), plain cross-entropy, AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping on validation macro-F1 (patience 5), max_len 256, bf16, seed 42.

| model                              | training rows A / B / Other   | rows   | epochs run   | best epoch   | val macro-F1   | minutes   |
|:-----------------------------------|:------------------------------|:-------|:-------------|:-------------|:---------------|:----------|
| Specialist A (95% of A rows)       | 6,125 / 296 / 6,893           | 13,314 | 12           | 7            | 0.9466         | 7.6       |
| Specialist B (95% of B rows)       | 323 / 5,614 / 6,894           | 12,831 | 17           | 12           | 0.9627         | 10.3      |
| Joint baseline (all training rows) | 6,448 / 5,910 / 13,787        | 26,145 | 20           | 19           | 0.9890         | 22.9      |

<details><summary>Specialist A (95% of A rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.69         | 0.4892         |
| 2       | 0.2261       | 0.8494         |
| 3       | 0.0854       | 0.8754         |
| 4       | 0.0509       | 0.9169         |
| 5       | 0.0324       | 0.9368         |
| 6       | 0.0224       | 0.9228         |
| 7       | 0.019        | 0.9466         |
| 8       | 0.0131       | 0.9431         |
| 9       | 0.0131       | 0.9436         |
| 10      | 0.0094       | 0.9334         |
| 11      | 0.0089       | 0.9217         |
| 12      | 0.0067       | 0.9335         |

</details>

<details><summary>Specialist B (95% of B rows): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.744        | 0.5241         |
| 2       | 0.3044       | 0.6885         |
| 3       | 0.1515       | 0.9308         |
| 4       | 0.0862       | 0.9124         |
| 5       | 0.0555       | 0.9491         |
| 6       | 0.0349       | 0.9464         |
| 7       | 0.021        | 0.9377         |
| 8       | 0.0186       | 0.9432         |
| 9       | 0.0132       | 0.9496         |
| 10      | 0.0152       | 0.9515         |
| 11      | 0.0127       | 0.9434         |
| 12      | 0.0117       | 0.9627         |
| 13      | 0.01         | 0.9544         |
| 14      | 0.0092       | 0.9543         |
| 15      | 0.0085       | 0.9564         |
| 16      | 0.0083       | 0.9449         |
| 17      | 0.0062       | 0.942          |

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
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5        | 0.9273         | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.8               | 0.9732         | 10               |
| Merged: TIES                             | ties                    | True        | density 1.0, lambda 1.25 | 0.9751         | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.9, lambda 1.25 | 0.9736         | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 6.4e-02, bf16 inference), ties: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 6.4e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 6.4e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.3270 | 0.2336 | 0.3826 | 0.7319 | 0.9285 | 0.9627 | 0.9691 | 0.9732 | 0.9712 | 0.9648 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.3953 | 0.6034 | 0.8782 | 0.9491 | 0.9611 | 0.9642 |
| 0.2           | 0.3703 | 0.8700 | 0.9557 | 0.9655 | 0.9672 | 0.9676 |
| 0.3           | 0.4890 | 0.9198 | 0.9694 | 0.9712 | 0.9722 | 0.9611 |
| 0.5           | 0.5314 | 0.9317 | 0.9734 | 0.9742 | 0.9720 | 0.9293 |
| 0.7           | 0.4902 | 0.9230 | 0.9676 | 0.9747 | 0.9718 | 0.9284 |
| 1.0           | 0.4031 | 0.8779 | 0.9653 | 0.9751 | 0.9723 | 0.9582 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.9190 | 0.9693 | 0.9668 | 0.9424 | 0.8325 | 0.4508 |
| 0.3           | 0.8587 | 0.9734 | 0.9683 | 0.9647 | 0.9316 | 0.6579 |
| 0.5           | 0.7341 | 0.9630 | 0.9735 | 0.9669 | 0.9519 | 0.7924 |
| 0.7           | 0.6000 | 0.9478 | 0.9733 | 0.9702 | 0.9622 | 0.8832 |
| 0.9           | 0.4602 | 0.9178 | 0.9663 | 0.9736 | 0.9718 | 0.9403 |

## Test results (7615 rows: A 1517, B 1644, Other 4454)

Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the softmax probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                                | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:-----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                                       | 0.5849     | 0.1950            | 0.3333         | 0.2460 [0.243, 0.249] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                         | 0.7136     | 0.6802            | 0.6147         | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | -0.3295 [-0.343, -0.318]       | –                                 |
| CodeBERT, no fine-tuning                             | 0.1992     | 0.0664            | 0.3333         | 0.1107 [0.107, 0.115] | 0.4918 [0.482, 0.501] | -0.8561 [-0.862, -0.850]       | –                                 |
| Specialist A (95% of A rows)                         | 0.9093     | 0.9325            | 0.8602         | 0.8790 [0.871, 0.887] | 0.9746 [0.971, 0.978] | -0.0878 [-0.096, -0.080]       | –                                 |
| Specialist B (95% of B rows)                         | 0.9445     | 0.9484            | 0.9206         | 0.9335 [0.927, 0.940] | 0.9829 [0.980, 0.986] | -0.0333 [-0.039, -0.028]       | –                                 |
| Joint baseline (all training rows)                   | 0.9708     | 0.9774            | 0.9579         | 0.9669 [0.962, 0.971] | 0.9922 [0.990, 0.994] | –                              | –                                 |
| Ensemble of the two specialists (mean probabilities) | 0.9506     | 0.9569            | 0.9280         | 0.9403 [0.934, 0.946] | 0.9911 [0.989, 0.993] | -0.0265 [-0.031, -0.022]       | –                                 |
| Merged: weight average (mergekit linear)             | 0.9052     | 0.9356            | 0.8509         | 0.8841 [0.876, 0.892] | 0.9614 [0.958, 0.965] | -0.0828 [-0.091, -0.075]       | -0.0562 [-0.064, -0.049]          |
| Merged: task arithmetic                              | 0.9402     | 0.9462            | 0.9104         | 0.9241 [0.917, 0.930] | 0.9834 [0.981, 0.986] | -0.0427 [-0.049, -0.037]       | -0.0162 [-0.022, -0.010]          |
| Merged: TIES (headline)                              | 0.9429     | 0.9483            | 0.9143         | 0.9272 [0.920, 0.933] | 0.9829 [0.980, 0.986] | -0.0396 [-0.046, -0.034]       | -0.0131 [-0.019, -0.007]          |
| Merged: DARE-TIES                                    | 0.9439     | 0.9486            | 0.9159         | 0.9284 [0.922, 0.934] | 0.9838 [0.981, 0.986] | -0.0384 [-0.044, -0.033]       | -0.0119 [-0.017, -0.006]          |

Per class, precision:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 0.5849  |
| TF-IDF + logistic regression                         | 0.6462 | 0.6520 | 0.7424  |
| CodeBERT, no fine-tuning                             | 0.1992 | 0.0000 | 0.0000  |
| Specialist A (95% of A rows)                         | 0.9086 | 0.9970 | 0.8919  |
| Specialist B (95% of B rows)                         | 0.9668 | 0.9393 | 0.9392  |
| Joint baseline (all training rows)                   | 0.9874 | 0.9833 | 0.9614  |
| Ensemble of the two specialists (mean probabilities) | 0.9562 | 0.9722 | 0.9424  |
| Merged: weight average (mergekit linear)             | 0.9894 | 0.9431 | 0.8744  |
| Merged: task arithmetic                              | 0.9387 | 0.9663 | 0.9336  |
| Merged: TIES                                         | 0.9360 | 0.9718 | 0.9372  |
| Merged: DARE-TIES                                    | 0.9347 | 0.9720 | 0.9391  |

Per class, recall:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 1.0000  |
| TF-IDF + logistic regression                         | 0.4997 | 0.4672 | 0.8774  |
| CodeBERT, no fine-tuning                             | 1.0000 | 0.0000 | 0.0000  |
| Specialist A (95% of A rows)                         | 0.9763 | 0.6058 | 0.9984  |
| Specialist B (95% of B rows)                         | 0.9209 | 0.8558 | 0.9852  |
| Joint baseline (all training rows)                   | 0.9835 | 0.8960 | 0.9942  |
| Ensemble of the two specialists (mean probabilities) | 0.9644 | 0.8285 | 0.9910  |
| Merged: weight average (mergekit linear)             | 0.8583 | 0.6959 | 0.9984  |
| Merged: task arithmetic                              | 0.9697 | 0.7676 | 0.9939  |
| Merged: TIES                                         | 0.9730 | 0.7755 | 0.9944  |
| Merged: DARE-TIES                                    | 0.9717 | 0.7816 | 0.9944  |

Per class, f1:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.0000 | 0.0000 | 0.7381  |
| TF-IDF + logistic regression                         | 0.5636 | 0.5443 | 0.8043  |
| CodeBERT, no fine-tuning                             | 0.3322 | 0.0000 | 0.0000  |
| Specialist A (95% of A rows)                         | 0.9412 | 0.7537 | 0.9422  |
| Specialist B (95% of B rows)                         | 0.9433 | 0.8956 | 0.9616  |
| Joint baseline (all training rows)                   | 0.9855 | 0.9376 | 0.9775  |
| Ensemble of the two specialists (mean probabilities) | 0.9603 | 0.8946 | 0.9661  |
| Merged: weight average (mergekit linear)             | 0.9192 | 0.8008 | 0.9323  |
| Merged: task arithmetic                              | 0.9540 | 0.8556 | 0.9628  |
| Merged: TIES                                         | 0.9541 | 0.8627 | 0.9649  |
| Merged: DARE-TIES                                    | 0.9528 | 0.8665 | 0.9660  |

Per class, auc:

| model                                                | A      | B      | Other   |
|:-----------------------------------------------------|:-------|:-------|:--------|
| Majority class                                       | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                         | 0.8817 | 0.8249 | 0.8542  |
| CodeBERT, no fine-tuning                             | 0.5417 | 0.4341 | 0.4996  |
| Specialist A (95% of A rows)                         | 0.9956 | 0.9576 | 0.9706  |
| Specialist B (95% of B rows)                         | 0.9811 | 0.9835 | 0.9840  |
| Joint baseline (all training rows)                   | 0.9977 | 0.9862 | 0.9929  |
| Ensemble of the two specialists (mean probabilities) | 0.9947 | 0.9887 | 0.9901  |
| Merged: weight average (mergekit linear)             | 0.9809 | 0.9282 | 0.9752  |
| Merged: task arithmetic                              | 0.9951 | 0.9664 | 0.9888  |
| Merged: TIES                                         | 0.9929 | 0.9693 | 0.9866  |
| Merged: DARE-TIES                                    | 0.9949 | 0.9693 | 0.9871  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[1517, 0, 0], [1644, 0, 0], [4454, 0, 0]]`
- Specialist A (95% of A rows): `[[1481, 0, 36], [145, 996, 503], [4, 3, 4447]]`
- Specialist B (95% of B rows): `[[1397, 30, 90], [43, 1407, 194], [5, 61, 4388]]`
- Joint baseline (all training rows): `[[1492, 0, 25], [18, 1473, 153], [1, 25, 4428]]`
- Ensemble of the two specialists (mean probabilities): `[[1463, 1, 53], [65, 1362, 217], [2, 38, 4414]]`
- Merged: weight average (mergekit linear): `[[1302, 62, 153], [14, 1144, 486], [0, 7, 4447]]`
- Merged: task arithmetic: `[[1471, 17, 29], [96, 1262, 286], [0, 27, 4427]]`
- Merged: TIES: `[[1476, 12, 29], [101, 1275, 268], [0, 25, 4429]]`
- Merged: DARE-TIES: `[[1474, 14, 29], [101, 1285, 258], [2, 23, 4429]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 7.986   | 9.318   | 13.169      | 0.131           | 0.235               | 0.279               | 0.344                   | 0.366                    |

