# Results: `runs/2026-11-18_18-37-41_ovr_k3_dis_s43` (one-vs-rest specialists, 1 'not mine' row per own row)

k = 3, **disjoint** setting (`reports/k3_settings_rationale.md`). Classes: A, B, C, Other. Taken from other runs: Specialist C from `runs/2026-11-18_15-38-21_ovr_k3_s43`; Joint baseline from `runs/2026-11-18_15-38-21_ovr_k3_s43`.

## Data and split

| split   | A    | B    | C    | Other   | rows   |
|:--------|:-----|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 3328 | 10459   | 26145  |
| val     | 652  | 655  | 323  | 1208    | 2838   |
| test    | 1517 | 1644 | 907  | 3547    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1, C: output 2). The joint model learns all 4 labels on all rows. Input `edit`, start `models/base_k3` (shared 4-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 43.

| model                                        | loss                  | training rows A / B / C / Other   | rows   | epochs run   | best epoch   | early stopping on             | taken from                          | best value   | minutes   |
|:---------------------------------------------|:----------------------|:----------------------------------|:-------|:-------------|:-------------|:------------------------------|:------------------------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 2,329 / 0 / 4,119         | 12,896 | 11           | 6            | val own-class AUC (no C rows) | –                                   | 0.9982       | 13.7      |
| Specialist B (is it B?)                      | binary CE on output 1 | 2,254 / 5,910 / 0 / 3,656         | 11,820 | 9            | 4            | val own-class AUC (no C rows) | –                                   | 0.9926       | 10.8      |
| Specialist C (is it C?)                      | binary CE on output 2 | 940 / 862 / 3,328 / 1,526         | 6,656  | 8            | 3            | val own-class AUC             | runs/2026-11-18_15-38-21_ovr_k3_s43 | 0.9985       | 5.7       |
| Joint baseline (all training rows, 4 labels) | 3-class cross-entropy | 6,448 / 5,910 / 3,328 / 10,459    | 26,145 | 12           | 7            | val macro-F1                  | runs/2026-11-18_15-38-21_ovr_k3_s43 | 0.9857       | 29.7      |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.576        | 0.9571        |
| 2       | 0.16         | 0.9969        |
| 3       | 0.0655       | 0.9977        |
| 4       | 0.0364       | 0.9977        |
| 5       | 0.0229       | 0.9977        |
| 6       | 0.0166       | 0.9982        |
| 7       | 0.0128       | 0.9975        |
| 8       | 0.0125       | 0.9965        |
| 9       | 0.0106       | 0.9969        |
| 10      | 0.0104       | 0.9967        |
| 11      | 0.0125       | 0.9981        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5866       | 0.9442        |
| 2       | 0.28         | 0.9804        |
| 3       | 0.1499       | 0.9871        |
| 4       | 0.091        | 0.9926        |
| 5       | 0.0543       | 0.9878        |
| 6       | 0.038        | 0.9905        |
| 7       | 0.0259       | 0.9876        |
| 8       | 0.0263       | 0.9877        |
| 9       | 0.017        | 0.9897        |

</details>

<details><summary>Specialist C (is it C?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5407       | 0.9745        |
| 2       | 0.1041       | 0.9965        |
| 3       | 0.0482       | 0.9985        |
| 4       | 0.0247       | 0.9985        |
| 5       | 0.017        | 0.997         |
| 6       | 0.0144       | 0.9973        |
| 7       | 0.0099       | 0.9967        |
| 8       | 0.011        | 0.9972        |

</details>

<details><summary>Joint baseline (all training rows, 4 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.9489       | 0.8895         |
| 2       | 0.1953       | 0.9675         |
| 3       | 0.0826       | 0.976          |
| 4       | 0.0471       | 0.978          |
| 5       | 0.0339       | 0.9841         |
| 6       | 0.0264       | 0.9814         |
| 7       | 0.0225       | 0.9857         |
| 8       | 0.0185       | 0.9802         |
| 9       | 0.0158       | 0.982          |
| 10      | 0.0142       | 0.9815         |
| 11      | 0.0138       | 0.9846         |
| 12      | 0.0115       | 0.9835         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   | G2   | Platt [coef, intercept]   | C rows seen (train / early-stopping val)   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|:-----|:--------------------------|:-------------------------------------------|
| Specialist A (is it A?) | 0.9982          | 0.9980                    | pass | 0.9743      | 0.9893   | 0.9817 | 0.989           | 0.018           | 0.009           | 0.002               | pass | 0.935, -1.078             | 0 / 0                                      |
| Specialist B (is it B?) | 0.9846          | 0.9925                    | pass | 0.7790      | 0.9527   | 0.8571 | 0.012           | 0.953           | 0.418           | 0.028               | FAIL | 0.685, -2.087             | 0 / 0                                      |
| Specialist C (is it C?) | 0.9985          | 0.9998                    | pass | 0.9271      | 0.9845   | 0.9550 | 0.003           | 0.012           | 0.985           | 0.012               | pass | 1.168, -2.845             | – (own class)                              |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads the own outputs (0 = A, 1 = B, 2 = C) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B, p_C and p_Other = (1 − p_A)(1 − p_B)(1 − p_C) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation     | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:-------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5        | 0.7181         | 0.5702                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.7               | 0.8681         | 0.7678                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.1, lambda 2.0  | 0.9098         | 0.5564                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.1, lambda 0.75 | 0.8644         | 0.7414                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 9.4e-02, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 9.4e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 9.4e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1771 | 0.4991 | 0.6796 | 0.7796 | 0.8311 | 0.8620 | 0.8681 | 0.8622 | 0.8331 | 0.7831 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.4796 | 0.7156 | 0.8237 | 0.8661 | 0.8871 | 0.9098 |
| 0.2           | 0.6024 | 0.7788 | 0.8404 | 0.8642 | 0.8623 | 0.7625 |
| 0.3           | 0.6332 | 0.7787 | 0.8245 | 0.8315 | 0.7982 | 0.6589 |
| 0.5           | 0.6266 | 0.7632 | 0.8052 | 0.8045 | 0.7405 | 0.6405 |
| 0.7           | 0.5904 | 0.7461 | 0.7969 | 0.8035 | 0.7610 | 0.6512 |
| 1.0           | 0.5462 | 0.7057 | 0.7823 | 0.8065 | 0.8029 | 0.6891 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8141 | 0.8644 | 0.7916 | 0.6026 | 0.4170 | 0.1493 |
| 0.3           | 0.7705 | 0.8631 | 0.8533 | 0.7634 | 0.6237 | 0.3044 |
| 0.5           | 0.7095 | 0.8262 | 0.8463 | 0.8031 | 0.6782 | 0.5207 |
| 0.7           | 0.6446 | 0.7855 | 0.8266 | 0.8173 | 0.7587 | 0.6265 |
| 0.9           | 0.5724 | 0.7314 | 0.7988 | 0.8143 | 0.7955 | 0.6708 |

## Test results (7615 rows: A 1517, B 1644, C 907, Other 3547)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9961          | 0.9357      | 0.9690   | 0.9521 | 0.969           | 0.045           | 0.025           | 0.001               |
| Specialist B (is it B?) | 0.9452          | 0.6952      | 0.8309   | 0.7570 | 0.015           | 0.831           | 0.497           | 0.036               |
| Specialist C (is it C?) | 0.9931          | 0.9367      | 0.9791   | 0.9574 | 0.007           | 0.016           | 0.979           | 0.006               |

4-class models. Macro = unweighted mean over A, B, C, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| CodeBERT, no fine-tuning                     | 0.1694     | 0.0911            | 0.2922         | 0.1303 [0.124, 0.136] | 0.5133 [0.504, 0.522] | -0.8412 [-0.848, -0.835]       |
| Joint baseline (all training rows, 4 labels) | 0.9705     | 0.9758            | 0.9680         | 0.9714 [0.968, 0.975] | 0.9957 [0.995, 0.997] | –                              |
| Merged: weight average (mergekit linear)     | 0.7456     | 0.7928            | 0.6788         | 0.7160 [0.705, 0.727] | 0.8981 [0.893, 0.903] | -0.2554 [-0.267, -0.244]       |
| Merged: task arithmetic                      | 0.8298     | 0.9040            | 0.7813         | 0.8241 [0.815, 0.833] | 0.9406 [0.936, 0.944] | -0.1473 [-0.157, -0.139]       |
| Merged: TIES (headline)                      | 0.8749     | 0.9187            | 0.8426         | 0.8717 [0.864, 0.879] | 0.9481 [0.944, 0.952] | -0.0997 [-0.107, -0.092]       |
| Merged: DARE-TIES                            | 0.8302     | 0.9000            | 0.7801         | 0.8233 [0.814, 0.832] | 0.9382 [0.934, 0.942] | -0.1481 [-0.158, -0.140]       |

What the calibration adds:

| model                                    | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:-----------------------------------------|:----------------------------------------|:----------------------|
| Merged: weight average (mergekit linear) | 0.5094                                  | 0.7160                |
| Merged: task arithmetic                  | 0.7309                                  | 0.8241                |
| Merged: TIES                             | 0.5651                                  | 0.8717                |
| Merged: DARE-TIES                        | 0.7080                                  | 0.8233                |

Per class, precision:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2221 | 0.0000 | 0.1425 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9739 | 0.9808 | 0.9880 | 0.9603  |
| Merged: weight average (mergekit linear)     | 0.8072 | 0.7933 | 0.8682 | 0.7026  |
| Merged: task arithmetic                      | 0.9913 | 0.8718 | 1.0000 | 0.7530  |
| Merged: TIES                                 | 0.9378 | 0.9214 | 0.9974 | 0.8184  |
| Merged: DARE-TIES                            | 0.9879 | 0.8539 | 1.0000 | 0.7583  |

Per class, recall:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.3771 | 0.0000 | 0.7916 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9835 | 0.9033 | 0.9956 | 0.9896  |
| Merged: weight average (mergekit linear)     | 0.5768 | 0.5043 | 0.6902 | 0.9439  |
| Merged: task arithmetic                      | 0.7548 | 0.5627 | 0.8192 | 0.9884  |
| Merged: TIES                                 | 0.8840 | 0.6563 | 0.8523 | 0.9780  |
| Merged: DARE-TIES                            | 0.7515 | 0.5864 | 0.7971 | 0.9853  |

Per class, f1:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2796 | 0.0000 | 0.2415 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9787 | 0.9405 | 0.9918 | 0.9747  |
| Merged: weight average (mergekit linear)     | 0.6728 | 0.6166 | 0.7690 | 0.8056  |
| Merged: task arithmetic                      | 0.8570 | 0.6839 | 0.9006 | 0.8548  |
| Merged: TIES                                 | 0.9101 | 0.7666 | 0.9191 | 0.8911  |
| Merged: DARE-TIES                            | 0.8536 | 0.6953 | 0.8871 | 0.8570  |

Per class, auc:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.5414 | 0.4345 | 0.5778 | 0.4997  |
| Joint baseline (all training rows, 4 labels) | 0.9981 | 0.9884 | 0.9984 | 0.9980  |
| Merged: weight average (mergekit linear)     | 0.9121 | 0.8204 | 0.9606 | 0.8994  |
| Merged: task arithmetic                      | 0.9646 | 0.8656 | 0.9924 | 0.9397  |
| Merged: TIES                                 | 0.9700 | 0.8970 | 0.9901 | 0.9353  |
| Merged: DARE-TIES                            | 0.9646 | 0.8652 | 0.9886 | 0.9345  |

Confusion matrices (rows = true A, B, C, Other; columns = predicted A, B, C, Other):

- CodeBERT, no fine-tuning: `[[572, 0, 945, 0], [578, 0, 1066, 0], [189, 0, 718, 0], [1236, 0, 2311, 0]]`
- Joint baseline (all training rows, 4 labels): `[[1492, 3, 0, 22], [40, 1485, 0, 119], [0, 0, 903, 4], [0, 26, 11, 3510]]`
- Merged: weight average (mergekit linear): `[[875, 30, 4, 608], [94, 829, 42, 679], [67, 84, 626, 130], [48, 102, 49, 3348]]`
- Merged: task arithmetic: `[[1145, 38, 0, 334], [8, 925, 0, 711], [1, 58, 743, 105], [1, 40, 0, 3506]]`
- Merged: TIES: `[[1341, 5, 0, 171], [57, 1079, 0, 508], [24, 19, 773, 91], [8, 68, 2, 3469]]`
- Merged: DARE-TIES: `[[1140, 51, 0, 326], [14, 964, 0, 666], [0, 62, 723, 122], [0, 52, 0, 3495]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_C‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_C)   | cos(τ_B, τ_C)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_C, τ_joint)   | cos(τ_A+τ_B+τ_C, τ_joint)   | opposite signs, A vs B   | opposite signs, A vs C   | opposite signs, B vs C   |
|:--------|:--------|:--------|:------------|:----------------|:----------------|:----------------|:--------------------|:--------------------|:--------------------|:----------------------------|:-------------------------|:-------------------------|:-------------------------|
| 6.765   | 6.773   | 4.093   | 11.151      | 0.073           | 0.057           | 0.056           | 0.175               | 0.152               | 0.146               | 0.255                       | 0.371                    | 0.375                    | 0.377                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage        | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:-------------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check        | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.02                     | 16.5         |
| adopt_spec_c | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.022                    | 53.2         |
| adopt_joint  | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.038                    | 54.8         |
| spec_b       | 10.7      | 0.0127    | 0.0054    | 0.0097    | 0.0277      | 0                            | 0.032                    | 70.7         |
| spec_a       | 13.7      | 0.0162    | 0.0068    | 0.0123    | 0.0353      | 0                            | 0.053                    | 70.9         |
| merge        | 10.2      | 0.0105    | 0.0052    | 0.0092    | 0.0249      | 0                            | 0.041                    | 61.6         |
| evaluate     | 5.3       | 0.0041    | 0.0026    | 0.0047    | 0.0115      | 0                            | 0.024                    | 47.1         |

