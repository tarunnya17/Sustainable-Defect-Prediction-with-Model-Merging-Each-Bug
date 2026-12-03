# Results: `runs/2026-11-18_14-05-01_ovr_k3` (one-vs-rest specialists, 1 'not mine' row per own row)

k = 3, **overlapped** setting (`reports/k3_settings_rationale.md`). Classes: A, B, C, Other. Taken from other runs: Specialist A from `runs/2026-11-05_04-24-19_ovr`; Specialist B from `runs/2026-11-05_04-24-19_ovr`.

## Data and split

| split   | A    | B    | C    | Other   | rows   |
|:--------|:-----|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 3328 | 10459   | 26145  |
| val     | 652  | 655  | 323  | 1208    | 2838   |
| test    | 1517 | 1644 | 907  | 3547    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1, C: output 2). The joint model learns all 4 labels on all rows. Input `edit`, start `models/base` (shared 4-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 42.

| model                                        | loss                  | training rows A / B / C / Other   | rows   | epochs run   | best epoch   | early stopping on   | taken from                   | best value   | minutes   |
|:---------------------------------------------|:----------------------|:----------------------------------|:-------|:-------------|:-------------|:--------------------|:-----------------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 1,935 / 1,090 / 3,423     | 12,896 | 10           | 5            | val own-class AUC   | runs/2026-11-05_04-24-19_ovr | 0.9993       | 12.6      |
| Specialist B (is it B?)                      | binary CE on output 1 | 1,883 / 5,910 / 972 / 3,055       | 11,820 | 11           | 6            | val own-class AUC   | runs/2026-11-05_04-24-19_ovr | 0.9924       | 13.4      |
| Specialist C (is it C?)                      | binary CE on output 2 | 940 / 862 / 3,328 / 1,526         | 6,656  | 11           | 6            | val own-class AUC   | –                            | 0.9990       | 7.8       |
| Joint baseline (all training rows, 4 labels) | 3-class cross-entropy | 6,448 / 5,910 / 3,328 / 10,459    | 26,145 | 10           | 5            | val macro-F1        | –                            | 0.9846       | 24.9      |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5819       | 0.953         |
| 2       | 0.1823       | 0.9945        |
| 3       | 0.0735       | 0.9963        |
| 4       | 0.0345       | 0.9985        |
| 5       | 0.0233       | 0.9993        |
| 6       | 0.0161       | 0.9987        |
| 7       | 0.0155       | 0.9975        |
| 8       | 0.0129       | 0.9981        |
| 9       | 0.0132       | 0.9983        |
| 10      | 0.011        | 0.9972        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5835       | 0.9297        |
| 2       | 0.2738       | 0.9776        |
| 3       | 0.1404       | 0.9891        |
| 4       | 0.0842       | 0.9901        |
| 5       | 0.0578       | 0.9853        |
| 6       | 0.0375       | 0.9924        |
| 7       | 0.0176       | 0.992         |
| 8       | 0.0228       | 0.9918        |
| 9       | 0.0178       | 0.9886        |
| 10      | 0.0196       | 0.992         |
| 11      | 0.0144       | 0.9905        |

</details>

<details><summary>Specialist C (is it C?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.554        | 0.9856        |
| 2       | 0.109        | 0.9966        |
| 3       | 0.0491       | 0.9987        |
| 4       | 0.0204       | 0.9974        |
| 5       | 0.0161       | 0.9977        |
| 6       | 0.0125       | 0.999         |
| 7       | 0.0092       | 0.9959        |
| 8       | 0.0087       | 0.9952        |
| 9       | 0.0105       | 0.9947        |
| 10      | 0.0091       | 0.995         |
| 11      | 0.0113       | 0.9984        |

</details>

<details><summary>Joint baseline (all training rows, 4 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.9479       | 0.862          |
| 2       | 0.1934       | 0.9481         |
| 3       | 0.084        | 0.9678         |
| 4       | 0.0429       | 0.9833         |
| 5       | 0.0345       | 0.9846         |
| 6       | 0.0235       | 0.9813         |
| 7       | 0.0236       | 0.9827         |
| 8       | 0.018        | 0.98           |
| 9       | 0.0201       | 0.982          |
| 10      | 0.0134       | 0.9822         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   | G2   | Platt [coef, intercept]   | C rows seen (train / early-stopping val)   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|:-----|:--------------------------|:-------------------------------------------|
| Specialist A (is it A?) | 0.9993          | 0.9986                    | pass | 0.9804      | 0.9954   | 0.9878 | 0.995           | 0.020           | 0.000           | 0.000               | pass | 1.115, -1.735             | 1090 / 323                                 |
| Specialist B (is it B?) | 0.9925          | 0.9934                    | pass | 0.9353      | 0.9496   | 0.9424 | 0.005           | 0.950           | 0.025           | 0.026               | pass | 0.704, -0.794             | 972 / 323                                  |
| Specialist C (is it C?) | 0.9990          | 1.0000                    | pass | 0.8969      | 0.9969   | 0.9443 | 0.006           | 0.015           | 0.997           | 0.019               | pass | 3.790, -16.884            | – (own class)                              |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads the own outputs (0 = A, 1 = B, 2 = C) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B, p_C and p_Other = (1 − p_A)(1 − p_B)(1 − p_C) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.8148         | 0.7316                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.9              | 0.9143         | 0.7987                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.2, lambda 2.0 | 0.9272         | 0.9059                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.7, lambda 1.5 | 0.9197         | 0.8744                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 8.6e-02, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 8.6e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 8.6e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1846 | 0.5487 | 0.7823 | 0.8524 | 0.8781 | 0.8945 | 0.9006 | 0.9053 | 0.9143 | 0.9130 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.5385 | 0.7879 | 0.8594 | 0.8878 | 0.8993 | 0.9115 |
| 0.2           | 0.6922 | 0.8527 | 0.8928 | 0.9079 | 0.9121 | 0.9272 |
| 0.3           | 0.7387 | 0.8694 | 0.8997 | 0.9072 | 0.9160 | 0.9080 |
| 0.5           | 0.7304 | 0.8652 | 0.8946 | 0.9042 | 0.9086 | 0.8899 |
| 0.7           | 0.6935 | 0.8603 | 0.8870 | 0.9020 | 0.9075 | 0.9003 |
| 1.0           | 0.6119 | 0.8203 | 0.8724 | 0.8984 | 0.9034 | 0.9165 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8628 | 0.8927 | 0.8994 | 0.8726 | 0.7596 | 0.1906 |
| 0.3           | 0.8504 | 0.8955 | 0.9115 | 0.9178 | 0.8940 | 0.6338 |
| 0.5           | 0.8196 | 0.8857 | 0.9090 | 0.9136 | 0.9143 | 0.8204 |
| 0.7           | 0.7634 | 0.8640 | 0.8972 | 0.9087 | 0.9197 | 0.8930 |
| 0.9           | 0.6618 | 0.8366 | 0.8843 | 0.8995 | 0.9048 | 0.9101 |

## Test results (7615 rows: A 1517, B 1644, C 907, Other 3547)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9970          | 0.9524      | 0.9769   | 0.9645 | 0.977           | 0.042           | 0.001           | 0.001               |
| Specialist B (is it B?) | 0.9616          | 0.8905      | 0.8060   | 0.8461 | 0.015           | 0.806           | 0.011           | 0.037               |
| Specialist C (is it C?) | 0.9991          | 0.9313      | 0.9868   | 0.9582 | 0.006           | 0.015           | 0.987           | 0.009               |

4-class models. Macro = unweighted mean over A, B, C, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| CodeBERT, no fine-tuning                     | 0.1694     | 0.0911            | 0.2922         | 0.1303 [0.124, 0.136] | 0.5133 [0.504, 0.522] | -0.8355 [-0.842, -0.828]       |
| Joint baseline (all training rows, 4 labels) | 0.9634     | 0.9757            | 0.9583         | 0.9657 [0.961, 0.969] | 0.9960 [0.995, 0.997] | –                              |
| Merged: weight average (mergekit linear)     | 0.7875     | 0.8422            | 0.7508         | 0.7802 [0.771, 0.789] | 0.9211 [0.917, 0.925] | -0.1855 [-0.195, -0.176]       |
| Merged: task arithmetic                      | 0.8733     | 0.9080            | 0.8518         | 0.8728 [0.865, 0.880] | 0.9597 [0.956, 0.963] | -0.0929 [-0.100, -0.086]       |
| Merged: TIES (headline)                      | 0.8768     | 0.9030            | 0.8481         | 0.8711 [0.864, 0.879] | 0.9572 [0.953, 0.961] | -0.0946 [-0.102, -0.087]       |
| Merged: DARE-TIES                            | 0.8710     | 0.8979            | 0.8414         | 0.8651 [0.857, 0.873] | 0.9561 [0.952, 0.960] | -0.1006 [-0.108, -0.093]       |

What the calibration adds:

| model                                    | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:-----------------------------------------|:----------------------------------------|:----------------------|
| Merged: weight average (mergekit linear) | 0.6583                                  | 0.7802                |
| Merged: task arithmetic                  | 0.7726                                  | 0.8728                |
| Merged: TIES                             | 0.8704                                  | 0.8711                |
| Merged: DARE-TIES                        | 0.8391                                  | 0.8651                |

Per class, precision:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2221 | 0.0000 | 0.1425 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9765 | 0.9853 | 1.0000 | 0.9408  |
| Merged: weight average (mergekit linear)     | 0.8410 | 0.8485 | 0.9489 | 0.7305  |
| Merged: task arithmetic                      | 0.9713 | 0.9107 | 0.9338 | 0.8164  |
| Merged: TIES                                 | 0.9739 | 0.8974 | 0.9127 | 0.8281  |
| Merged: DARE-TIES                            | 0.9787 | 0.9048 | 0.8889 | 0.8194  |

Per class, recall:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.3771 | 0.0000 | 0.7916 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9842 | 0.8589 | 0.9956 | 0.9946  |
| Merged: weight average (mergekit linear)     | 0.6625 | 0.5176 | 0.8809 | 0.9422  |
| Merged: task arithmetic                      | 0.9143 | 0.6515 | 0.8864 | 0.9552  |
| Merged: TIES                                 | 0.9361 | 0.7287 | 0.7839 | 0.9439  |
| Merged: DARE-TIES                            | 0.9097 | 0.7281 | 0.7850 | 0.9428  |

Per class, f1:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2796 | 0.0000 | 0.2415 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9803 | 0.9178 | 0.9978 | 0.9670  |
| Merged: weight average (mergekit linear)     | 0.7412 | 0.6430 | 0.9137 | 0.8230  |
| Merged: task arithmetic                      | 0.9419 | 0.7596 | 0.9095 | 0.8803  |
| Merged: TIES                                 | 0.9546 | 0.8043 | 0.8434 | 0.8822  |
| Merged: DARE-TIES                            | 0.9429 | 0.8069 | 0.8337 | 0.8768  |

Per class, auc:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.5414 | 0.4345 | 0.5778 | 0.4997  |
| Joint baseline (all training rows, 4 labels) | 0.9970 | 0.9893 | 1.0000 | 0.9978  |
| Merged: weight average (mergekit linear)     | 0.9252 | 0.8471 | 0.9962 | 0.9158  |
| Merged: task arithmetic                      | 0.9884 | 0.9110 | 0.9925 | 0.9471  |
| Merged: TIES                                 | 0.9932 | 0.9167 | 0.9868 | 0.9320  |
| Merged: DARE-TIES                            | 0.9901 | 0.9205 | 0.9868 | 0.9269  |

Confusion matrices (rows = true A, B, C, Other; columns = predicted A, B, C, Other):

- CodeBERT, no fine-tuning: `[[572, 0, 945, 0], [578, 0, 1066, 0], [189, 0, 718, 0], [1236, 0, 2311, 0]]`
- Joint baseline (all training rows, 4 labels): `[[1493, 1, 0, 23], [36, 1412, 0, 196], [0, 1, 903, 3], [0, 19, 0, 3528]]`
- Merged: weight average (mergekit linear): `[[1005, 41, 2, 469], [118, 851, 7, 668], [4, 8, 799, 96], [68, 103, 34, 3342]]`
- Merged: task arithmetic: `[[1387, 5, 0, 125], [35, 1071, 2, 536], [0, 2, 804, 101], [6, 98, 55, 3388]]`
- Merged: TIES: `[[1420, 4, 0, 93], [31, 1198, 8, 407], [0, 1, 711, 195], [7, 132, 60, 3348]]`
- Merged: DARE-TIES: `[[1380, 5, 0, 132], [28, 1197, 7, 412], [0, 2, 712, 193], [2, 119, 82, 3344]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_C‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_C)   | cos(τ_B, τ_C)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_C, τ_joint)   | cos(τ_A+τ_B+τ_C, τ_joint)   | opposite signs, A vs B   | opposite signs, A vs C   | opposite signs, B vs C   |
|:--------|:--------|:--------|:------------|:----------------|:----------------|:----------------|:--------------------|:--------------------|:--------------------|:----------------------------|:-------------------------|:-------------------------|:-------------------------|
| 6.695   | 7.792   | 4.983   | 9.985       | 0.074           | 0.061           | 0.063           | 0.174               | 0.170               | 0.156               | 0.269                       | 0.373                    | 0.374                    | 0.374                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage        | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:-------------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check        | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.035                    | 16.3         |
| adopt_spec_a | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.025                    | 55.5         |
| adopt_spec_b | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.027                    | 54.6         |
| spec_c       | 7.8       | 0.0092    | 0.0039    | 0.0070    | 0.0201      | 0                            | 0.097                    | 70.5         |
| joint        | 24.8      | 0.0295    | 0.0124    | 0.0223    | 0.0642      | 0                            | 0.058                    | 71.2         |
| merge        | 10.0      | 0.0104    | 0.0051    | 0.0090    | 0.0245      | 0                            | 0.063                    | 62.1         |
| evaluate     | 5.3       | 0.0041    | 0.0026    | 0.0047    | 0.0115      | 0                            | 0.018                    | 46.8         |

