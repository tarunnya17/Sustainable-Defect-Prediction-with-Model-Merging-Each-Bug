# Results: `runs/2026-11-18_19-30-45_ovr_k3_dis_s44` (one-vs-rest specialists, 1 'not mine' row per own row)

k = 3, **disjoint** setting (`reports/k3_settings_rationale.md`). Classes: A, B, C, Other. Taken from other runs: Specialist C from `runs/2026-11-18_16-42-20_ovr_k3_s44`; Joint baseline from `runs/2026-11-18_16-42-20_ovr_k3_s44`.

## Data and split

| split   | A    | B    | C    | Other   | rows   |
|:--------|:-----|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 3328 | 10459   | 26145  |
| val     | 652  | 655  | 323  | 1208    | 2838   |
| test    | 1517 | 1644 | 907  | 3547    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1, C: output 2). The joint model learns all 4 labels on all rows. Input `edit`, start `models/base_k3` (shared 4-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 44.

| model                                        | loss                  | training rows A / B / C / Other   | rows   | epochs run   | best epoch   | early stopping on             | taken from                          | best value   | minutes   |
|:---------------------------------------------|:----------------------|:----------------------------------|:-------|:-------------|:-------------|:------------------------------|:------------------------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 2,329 / 0 / 4,119         | 12,896 | 14           | 9            | val own-class AUC (no C rows) | –                                   | 0.9990       | 17.4      |
| Specialist B (is it B?)                      | binary CE on output 1 | 2,254 / 5,910 / 0 / 3,656         | 11,820 | 14           | 9            | val own-class AUC (no C rows) | –                                   | 0.9917       | 16.8      |
| Specialist C (is it C?)                      | binary CE on output 2 | 940 / 862 / 3,328 / 1,526         | 6,656  | 9            | 4            | val own-class AUC             | runs/2026-11-18_16-42-20_ovr_k3_s44 | 0.9994       | 6.4       |
| Joint baseline (all training rows, 4 labels) | 3-class cross-entropy | 6,448 / 5,910 / 3,328 / 10,459    | 26,145 | 10           | 5            | val macro-F1                  | runs/2026-11-18_16-42-20_ovr_k3_s44 | 0.9820       | 24.8      |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5771       | 0.9491        |
| 2       | 0.1732       | 0.9945        |
| 3       | 0.0608       | 0.997         |
| 4       | 0.0292       | 0.9986        |
| 5       | 0.0207       | 0.9981        |
| 6       | 0.0157       | 0.9979        |
| 7       | 0.0154       | 0.9969        |
| 8       | 0.0133       | 0.9971        |
| 9       | 0.0133       | 0.999         |
| 10      | 0.0122       | 0.9984        |
| 11      | 0.0088       | 0.9976        |
| 12      | 0.0074       | 0.9966        |
| 13      | 0.0098       | 0.9975        |
| 14      | 0.0087       | 0.9972        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.582        | 0.9359        |
| 2       | 0.2756       | 0.9818        |
| 3       | 0.1426       | 0.987         |
| 4       | 0.0916       | 0.9911        |
| 5       | 0.0587       | 0.9914        |
| 6       | 0.0386       | 0.9876        |
| 7       | 0.0239       | 0.985         |
| 8       | 0.0251       | 0.9888        |
| 9       | 0.0196       | 0.9917        |
| 10      | 0.0156       | 0.9894        |
| 11      | 0.0167       | 0.988         |
| 12      | 0.0155       | 0.987         |
| 13      | 0.0118       | 0.9826        |
| 14      | 0.0133       | 0.9839        |

</details>

<details><summary>Specialist C (is it C?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.548        | 0.9723        |
| 2       | 0.113        | 0.998         |
| 3       | 0.0399       | 0.9982        |
| 4       | 0.0271       | 0.9994        |
| 5       | 0.019        | 0.9982        |
| 6       | 0.0164       | 0.9978        |
| 7       | 0.0119       | 0.9988        |
| 8       | 0.0119       | 0.999         |
| 9       | 0.0104       | 0.9988        |

</details>

<details><summary>Joint baseline (all training rows, 4 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.9406       | 0.8845         |
| 2       | 0.1915       | 0.9696         |
| 3       | 0.0816       | 0.9766         |
| 4       | 0.044        | 0.9802         |
| 5       | 0.0328       | 0.982          |
| 6       | 0.0269       | 0.9765         |
| 7       | 0.0194       | 0.9758         |
| 8       | 0.0178       | 0.9803         |
| 9       | 0.0154       | 0.9734         |
| 10      | 0.0175       | 0.9802         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   | G2   | Platt [coef, intercept]   | C rows seen (train / early-stopping val)   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|:-----|:--------------------------|:-------------------------------------------|
| Specialist A (is it A?) | 0.9990          | 0.9965                    | pass | 0.9744      | 0.9923   | 0.9833 | 0.992           | 0.012           | 0.022           | 0.002               | pass | 0.976, -1.295             | 0 / 0                                      |
| Specialist B (is it B?) | 0.9821          | 0.9963                    | FAIL | 0.7689      | 0.9450   | 0.8479 | 0.005           | 0.945           | 0.464           | 0.027               | FAIL | 0.535, -1.513             | 0 / 0                                      |
| Specialist C (is it C?) | 0.9994          | 0.9999                    | pass | 0.9119      | 0.9938   | 0.9511 | 0.002           | 0.008           | 0.994           | 0.021               | pass | 3.201, -13.495            | – (own class)                              |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads the own outputs (0 = A, 1 = B, 2 = C) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B, p_C and p_Other = (1 − p_A)(1 − p_B)(1 − p_C) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.7509         | 0.5098                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.7              | 0.8830         | 0.6967                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.1, lambda 2.0 | 0.9119         | 0.6973                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.0 | 0.8794         | 0.6839                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 2.0e-01, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 2.0e-01, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 2.0e-01, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1720 | 0.5037 | 0.7104 | 0.8074 | 0.8502 | 0.8746 | 0.8830 | 0.8796 | 0.8581 | 0.8228 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.4118 | 0.7033 | 0.8320 | 0.8717 | 0.8933 | 0.9119 |
| 0.2           | 0.6094 | 0.8029 | 0.8719 | 0.8929 | 0.8974 | 0.8461 |
| 0.3           | 0.6363 | 0.8135 | 0.8720 | 0.8901 | 0.8673 | 0.7033 |
| 0.5           | 0.6334 | 0.7891 | 0.8575 | 0.8613 | 0.8326 | 0.6597 |
| 0.7           | 0.5869 | 0.7588 | 0.8406 | 0.8570 | 0.8440 | 0.6840 |
| 1.0           | 0.5314 | 0.7224 | 0.8155 | 0.8524 | 0.8559 | 0.8025 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8415 | 0.8761 | 0.8390 | 0.6799 | 0.4636 | 0.1493 |
| 0.3           | 0.7992 | 0.8707 | 0.8763 | 0.8264 | 0.6757 | 0.4014 |
| 0.5           | 0.7400 | 0.8529 | 0.8794 | 0.8654 | 0.7977 | 0.5380 |
| 0.7           | 0.6551 | 0.8072 | 0.8601 | 0.8696 | 0.8539 | 0.6706 |
| 0.9           | 0.5728 | 0.7455 | 0.8322 | 0.8558 | 0.8571 | 0.7618 |

## Test results (7615 rows: A 1517, B 1644, C 907, Other 3547)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9987          | 0.9241      | 0.9954   | 0.9584 | 0.995           | 0.055           | 0.029           | 0.002               |
| Specialist B (is it B?) | 0.9449          | 0.7080      | 0.8157   | 0.7581 | 0.007           | 0.816           | 0.523           | 0.019               |
| Specialist C (is it C?) | 0.9993          | 0.9569      | 0.9779   | 0.9673 | 0.001           | 0.006           | 0.978           | 0.008               |

4-class models. Macro = unweighted mean over A, B, C, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| CodeBERT, no fine-tuning                     | 0.1694     | 0.0911            | 0.2922         | 0.1303 [0.124, 0.136] | 0.5133 [0.504, 0.522] | -0.8364 [-0.843, -0.829]       |
| Joint baseline (all training rows, 4 labels) | 0.9638     | 0.9772            | 0.9585         | 0.9666 [0.963, 0.971] | 0.9975 [0.997, 0.998] | –                              |
| Merged: weight average (mergekit linear)     | 0.7426     | 0.8085            | 0.6732         | 0.7136 [0.702, 0.724] | 0.8984 [0.893, 0.903] | -0.2531 [-0.265, -0.242]       |
| Merged: task arithmetic                      | 0.8456     | 0.9074            | 0.8005         | 0.8403 [0.832, 0.849] | 0.9481 [0.944, 0.952] | -0.1263 [-0.135, -0.118]       |
| Merged: TIES (headline)                      | 0.8685     | 0.9246            | 0.8315         | 0.8670 [0.859, 0.875] | 0.9585 [0.955, 0.962] | -0.0996 [-0.107, -0.093]       |
| Merged: DARE-TIES                            | 0.8508     | 0.9095            | 0.8011         | 0.8423 [0.833, 0.851] | 0.9474 [0.943, 0.952] | -0.1243 [-0.134, -0.117]       |

What the calibration adds:

| model                                    | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:-----------------------------------------|:----------------------------------------|:----------------------|
| Merged: weight average (mergekit linear) | 0.4461                                  | 0.7136                |
| Merged: task arithmetic                  | 0.6758                                  | 0.8403                |
| Merged: TIES                             | 0.6990                                  | 0.8670                |
| Merged: DARE-TIES                        | 0.6619                                  | 0.8423                |

Per class, precision:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2221 | 0.0000 | 0.1425 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9868 | 0.9840 | 1.0000 | 0.9380  |
| Merged: weight average (mergekit linear)     | 0.8712 | 0.7797 | 0.8934 | 0.6895  |
| Merged: task arithmetic                      | 0.9922 | 0.8752 | 0.9855 | 0.7767  |
| Merged: TIES                                 | 0.9867 | 0.9284 | 0.9859 | 0.7973  |
| Merged: DARE-TIES                            | 0.9882 | 0.8838 | 0.9818 | 0.7841  |

Per class, recall:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.3771 | 0.0000 | 0.7916 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9875 | 0.8625 | 0.9901 | 0.9938  |
| Merged: weight average (mergekit linear)     | 0.4951 | 0.5189 | 0.7211 | 0.9577  |
| Merged: task arithmetic                      | 0.7508 | 0.6399 | 0.8247 | 0.9867  |
| Merged: TIES                                 | 0.8299 | 0.6624 | 0.8479 | 0.9859  |
| Merged: DARE-TIES                            | 0.7752 | 0.6661 | 0.7751 | 0.9882  |

Per class, f1:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2796 | 0.0000 | 0.2415 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9871 | 0.9193 | 0.9950 | 0.9651  |
| Merged: weight average (mergekit linear)     | 0.6314 | 0.6231 | 0.7980 | 0.8017  |
| Merged: task arithmetic                      | 0.8548 | 0.7393 | 0.8980 | 0.8692  |
| Merged: TIES                                 | 0.9015 | 0.7732 | 0.9117 | 0.8816  |
| Merged: DARE-TIES                            | 0.8689 | 0.7596 | 0.8663 | 0.8744  |

Per class, auc:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.5414 | 0.4345 | 0.5778 | 0.4997  |
| Joint baseline (all training rows, 4 labels) | 0.9985 | 0.9944 | 1.0000 | 0.9969  |
| Merged: weight average (mergekit linear)     | 0.8962 | 0.8317 | 0.9753 | 0.8905  |
| Merged: task arithmetic                      | 0.9629 | 0.9068 | 0.9820 | 0.9408  |
| Merged: TIES                                 | 0.9621 | 0.9121 | 0.9958 | 0.9641  |
| Merged: DARE-TIES                            | 0.9646 | 0.9135 | 0.9703 | 0.9414  |

Confusion matrices (rows = true A, B, C, Other; columns = predicted A, B, C, Other):

- CodeBERT, no fine-tuning: `[[572, 0, 945, 0], [578, 0, 1066, 0], [189, 0, 718, 0], [1236, 0, 2311, 0]]`
- Joint baseline (all training rows, 4 labels): `[[1498, 1, 0, 18], [20, 1418, 0, 206], [0, 0, 898, 9], [0, 22, 0, 3525]]`
- Merged: weight average (mergekit linear): `[[751, 46, 2, 718], [46, 853, 37, 708], [33, 116, 654, 104], [32, 79, 39, 3397]]`
- Merged: task arithmetic: `[[1139, 19, 0, 359], [8, 1052, 0, 584], [1, 95, 748, 63], [0, 36, 11, 3500]]`
- Merged: TIES: `[[1259, 3, 0, 255], [12, 1089, 3, 540], [5, 39, 769, 94], [0, 42, 8, 3497]]`
- Merged: DARE-TIES: `[[1176, 7, 0, 334], [8, 1095, 0, 541], [6, 108, 703, 90], [0, 29, 13, 3505]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_C‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_C)   | cos(τ_B, τ_C)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_C, τ_joint)   | cos(τ_A+τ_B+τ_C, τ_joint)   | opposite signs, A vs B   | opposite signs, A vs C   | opposite signs, B vs C   |
|:--------|:--------|:--------|:------------|:----------------|:----------------|:----------------|:--------------------|:--------------------|:--------------------|:----------------------------|:-------------------------|:-------------------------|:-------------------------|
| 7.529   | 8.364   | 4.619   | 9.886       | 0.070           | 0.051           | 0.058           | 0.171               | 0.174               | 0.165               | 0.273                       | 0.372                    | 0.377                    | 0.376                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage        | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:-------------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check        | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.04                     | 16.6         |
| adopt_spec_c | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.142                    | 55.0         |
| adopt_joint  | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.158                    | 53.7         |
| spec_a       | 17.3      | 0.0205    | 0.0087    | 0.0156    | 0.0448      | 0                            | 0.069                    | 70.9         |
| spec_b       | 16.8      | 0.0198    | 0.0084    | 0.0151    | 0.0433      | 0                            | 0.047                    | 70.9         |
| merge        | 10.1      | 0.0104    | 0.0051    | 0.0091    | 0.0246      | 0                            | 0.034                    | 62.0         |
| evaluate     | 5.3       | 0.0041    | 0.0026    | 0.0047    | 0.0115      | 0                            | 0.025                    | 46.9         |

