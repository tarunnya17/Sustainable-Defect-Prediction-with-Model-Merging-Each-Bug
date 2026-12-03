# Results: `runs/2026-11-18_17-42-00_ovr_k3_dis` (one-vs-rest specialists, 1 'not mine' row per own row)

k = 3, **disjoint** setting (`reports/k3_settings_rationale.md`). Classes: A, B, C, Other. Taken from other runs: Specialist C from `runs/2026-11-18_14-05-01_ovr_k3`; Joint baseline from `runs/2026-11-18_14-05-01_ovr_k3`.

## Data and split

| split   | A    | B    | C    | Other   | rows   |
|:--------|:-----|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 3328 | 10459   | 26145  |
| val     | 652  | 655  | 323  | 1208    | 2838   |
| test    | 1517 | 1644 | 907  | 3547    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1, C: output 2). The joint model learns all 4 labels on all rows. Input `edit`, start `models/base_k3` (shared 4-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 42.

| model                                        | loss                  | training rows A / B / C / Other   | rows   | epochs run   | best epoch   | early stopping on             | taken from                      | best value   | minutes   |
|:---------------------------------------------|:----------------------|:----------------------------------|:-------|:-------------|:-------------|:------------------------------|:--------------------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 2,329 / 0 / 4,119         | 12,896 | 11           | 6            | val own-class AUC (no C rows) | –                               | 0.9992       | 13.7      |
| Specialist B (is it B?)                      | binary CE on output 1 | 2,254 / 5,910 / 0 / 3,656         | 11,820 | 11           | 6            | val own-class AUC (no C rows) | –                               | 0.9939       | 13.3      |
| Specialist C (is it C?)                      | binary CE on output 2 | 940 / 862 / 3,328 / 1,526         | 6,656  | 11           | 6            | val own-class AUC             | runs/2026-11-18_14-05-01_ovr_k3 | 0.9990       | 7.8       |
| Joint baseline (all training rows, 4 labels) | 3-class cross-entropy | 6,448 / 5,910 / 3,328 / 10,459    | 26,145 | 10           | 5            | val macro-F1                  | runs/2026-11-18_14-05-01_ovr_k3 | 0.9846       | 24.9      |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5763       | 0.9537        |
| 2       | 0.1934       | 0.9906        |
| 3       | 0.0587       | 0.998         |
| 4       | 0.0364       | 0.9992        |
| 5       | 0.0215       | 0.9989        |
| 6       | 0.0193       | 0.9992        |
| 7       | 0.0175       | 0.9948        |
| 8       | 0.0155       | 0.9985        |
| 9       | 0.0132       | 0.9985        |
| 10      | 0.0114       | 0.9962        |
| 11      | 0.0101       | 0.9983        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.586        | 0.9299        |
| 2       | 0.2755       | 0.9829        |
| 3       | 0.1384       | 0.9911        |
| 4       | 0.0842       | 0.9878        |
| 5       | 0.0562       | 0.9885        |
| 6       | 0.043        | 0.9939        |
| 7       | 0.0299       | 0.9904        |
| 8       | 0.0243       | 0.9862        |
| 9       | 0.0191       | 0.9886        |
| 10      | 0.0188       | 0.9919        |
| 11      | 0.0141       | 0.9931        |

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
| Specialist A (is it A?) | 0.9991          | 0.9986                    | pass | 0.9803      | 0.9923   | 0.9863 | 0.992           | 0.015           | 0.003           | 0.002               | pass | 0.992, -1.138             | 0 / 0                                      |
| Specialist B (is it B?) | 0.9848          | 0.9934                    | pass | 0.8010      | 0.9466   | 0.8677 | 0.006           | 0.947           | 0.353           | 0.030               | FAIL | 0.608, -1.652             | 0 / 0                                      |
| Specialist C (is it C?) | 0.9990          | 1.0000                    | pass | 0.8969      | 0.9969   | 0.9443 | 0.006           | 0.015           | 0.997           | 0.019               | pass | 3.790, -16.884            | – (own class)                              |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads the own outputs (0 = A, 1 = B, 2 = C) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B, p_C and p_Other = (1 − p_A)(1 − p_B)(1 − p_C) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation     | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:-------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5        | 0.7897         | 0.6050                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.7               | 0.8880         | 0.7955                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.1, lambda 2.0  | 0.9044         | 0.9080                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.7, lambda 1.25 | 0.9017         | 0.7713                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1675 | 0.5524 | 0.7553 | 0.8366 | 0.8668 | 0.8812 | 0.8880 | 0.8826 | 0.8717 | 0.8392 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.4838 | 0.7575 | 0.8423 | 0.8668 | 0.8885 | 0.9044 |
| 0.2           | 0.6714 | 0.8379 | 0.8761 | 0.8954 | 0.8973 | 0.8750 |
| 0.3           | 0.7132 | 0.8449 | 0.8844 | 0.8992 | 0.8913 | 0.8266 |
| 0.5           | 0.7085 | 0.8391 | 0.8867 | 0.8987 | 0.8913 | 0.7900 |
| 0.7           | 0.6676 | 0.8194 | 0.8813 | 0.8943 | 0.8965 | 0.8202 |
| 1.0           | 0.5939 | 0.7869 | 0.8587 | 0.8881 | 0.8938 | 0.8796 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8542 | 0.8844 | 0.8616 | 0.7197 | 0.5158 | 0.1665 |
| 0.3           | 0.8345 | 0.8908 | 0.8928 | 0.8549 | 0.7306 | 0.2819 |
| 0.5           | 0.7863 | 0.8813 | 0.8989 | 0.8921 | 0.8565 | 0.5815 |
| 0.7           | 0.7359 | 0.8496 | 0.8937 | 0.9017 | 0.8946 | 0.7691 |
| 0.9           | 0.6364 | 0.8109 | 0.8769 | 0.8954 | 0.8948 | 0.8655 |

## Test results (7615 rows: A 1517, B 1644, C 907, Other 3547)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9930          | 0.9620      | 0.9842   | 0.9730 | 0.984           | 0.032           | 0.006           | 0.001               |
| Specialist B (is it B?) | 0.9514          | 0.7200      | 0.8589   | 0.7834 | 0.011           | 0.859           | 0.411           | 0.045               |
| Specialist C (is it C?) | 0.9991          | 0.9313      | 0.9868   | 0.9582 | 0.006           | 0.015           | 0.987           | 0.009               |

4-class models. Macro = unweighted mean over A, B, C, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| CodeBERT, no fine-tuning                     | 0.1694     | 0.0911            | 0.2922         | 0.1303 [0.124, 0.136] | 0.5133 [0.504, 0.522] | -0.8355 [-0.842, -0.828]       |
| Joint baseline (all training rows, 4 labels) | 0.9634     | 0.9757            | 0.9583         | 0.9657 [0.961, 0.969] | 0.9960 [0.995, 0.997] | –                              |
| Merged: weight average (mergekit linear)     | 0.7769     | 0.8458            | 0.7183         | 0.7598 [0.750, 0.769] | 0.9156 [0.911, 0.920] | -0.2059 [-0.216, -0.197]       |
| Merged: task arithmetic                      | 0.8695     | 0.9296            | 0.8390         | 0.8731 [0.866, 0.881] | 0.9549 [0.951, 0.959] | -0.0926 [-0.099, -0.086]       |
| Merged: TIES (headline)                      | 0.8737     | 0.9279            | 0.8480         | 0.8786 [0.871, 0.886] | 0.9590 [0.955, 0.962] | -0.0872 [-0.094, -0.080]       |
| Merged: DARE-TIES                            | 0.8793     | 0.9312            | 0.8403         | 0.8767 [0.869, 0.884] | 0.9575 [0.954, 0.961] | -0.0890 [-0.096, -0.082]       |

What the calibration adds:

| model                                    | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:-----------------------------------------|:----------------------------------------|:----------------------|
| Merged: weight average (mergekit linear) | 0.5576                                  | 0.7598                |
| Merged: task arithmetic                  | 0.7758                                  | 0.8731                |
| Merged: TIES                             | 0.8846                                  | 0.8786                |
| Merged: DARE-TIES                        | 0.7487                                  | 0.8767                |

Per class, precision:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2221 | 0.0000 | 0.1425 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9765 | 0.9853 | 1.0000 | 0.9408  |
| Merged: weight average (mergekit linear)     | 0.8837 | 0.8386 | 0.9469 | 0.7139  |
| Merged: task arithmetic                      | 1.0000 | 0.9245 | 0.9988 | 0.7949  |
| Merged: TIES                                 | 0.9872 | 0.9239 | 0.9965 | 0.8039  |
| Merged: DARE-TIES                            | 1.0000 | 0.9105 | 1.0000 | 0.8144  |

Per class, recall:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.3771 | 0.0000 | 0.7916 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9842 | 0.8589 | 0.9956 | 0.9946  |
| Merged: weight average (mergekit linear)     | 0.6262 | 0.5152 | 0.7663 | 0.9653  |
| Merged: task arithmetic                      | 0.7792 | 0.6782 | 0.9129 | 0.9856  |
| Merged: TIES                                 | 0.7607 | 0.7159 | 0.9361 | 0.9791  |
| Merged: DARE-TIES                            | 0.8075 | 0.7360 | 0.8280 | 0.9896  |

Per class, f1:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2796 | 0.0000 | 0.2415 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9803 | 0.9178 | 0.9978 | 0.9670  |
| Merged: weight average (mergekit linear)     | 0.7330 | 0.6383 | 0.8470 | 0.8208  |
| Merged: task arithmetic                      | 0.8759 | 0.7825 | 0.9539 | 0.8801  |
| Merged: TIES                                 | 0.8593 | 0.8067 | 0.9653 | 0.8829  |
| Merged: DARE-TIES                            | 0.8935 | 0.8140 | 0.9059 | 0.8935  |

Per class, auc:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.5414 | 0.4345 | 0.5778 | 0.4997  |
| Joint baseline (all training rows, 4 labels) | 0.9970 | 0.9893 | 1.0000 | 0.9978  |
| Merged: weight average (mergekit linear)     | 0.9270 | 0.8438 | 0.9806 | 0.9111  |
| Merged: task arithmetic                      | 0.9723 | 0.9176 | 0.9899 | 0.9399  |
| Merged: TIES                                 | 0.9659 | 0.9222 | 0.9904 | 0.9574  |
| Merged: DARE-TIES                            | 0.9790 | 0.9291 | 0.9806 | 0.9413  |

Confusion matrices (rows = true A, B, C, Other; columns = predicted A, B, C, Other):

- CodeBERT, no fine-tuning: `[[572, 0, 945, 0], [578, 0, 1066, 0], [189, 0, 718, 0], [1236, 0, 2311, 0]]`
- Joint baseline (all training rows, 4 labels): `[[1493, 1, 0, 23], [36, 1412, 0, 196], [0, 1, 903, 3], [0, 19, 0, 3528]]`
- Merged: weight average (mergekit linear): `[[950, 41, 3, 523], [54, 847, 10, 733], [17, 79, 695, 116], [54, 43, 26, 3424]]`
- Merged: task arithmetic: `[[1182, 18, 0, 317], [0, 1115, 0, 529], [0, 23, 828, 56], [0, 50, 1, 3496]]`
- Merged: TIES: `[[1154, 4, 0, 359], [13, 1177, 0, 454], [0, 24, 849, 34], [2, 69, 3, 3473]]`
- Merged: DARE-TIES: `[[1225, 21, 0, 271], [0, 1210, 0, 434], [0, 61, 751, 95], [0, 37, 0, 3510]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_C‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_C)   | cos(τ_B, τ_C)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_C, τ_joint)   | cos(τ_A+τ_B+τ_C, τ_joint)   | opposite signs, A vs B   | opposite signs, A vs C   | opposite signs, B vs C   |
|:--------|:--------|:--------|:------------|:----------------|:----------------|:----------------|:--------------------|:--------------------|:--------------------|:----------------------------|:-------------------------|:-------------------------|:-------------------------|
| 7.047   | 7.718   | 4.983   | 9.985       | 0.067           | 0.052           | 0.056           | 0.164               | 0.164               | 0.156               | 0.262                       | 0.373                    | 0.376                    | 0.377                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage        | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:-------------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check        | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.019                    | 16.5         |
| adopt_spec_c | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.036                    | 54.9         |
| adopt_joint  | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.018                    | 55.9         |
| spec_a       | 13.7      | 0.0162    | 0.0068    | 0.0123    | 0.0353      | 0                            | 0.023                    | 70.8         |
| spec_b       | 13.2      | 0.0156    | 0.0066    | 0.0119    | 0.0342      | 0                            | 0.054                    | 70.8         |
| merge        | 10.3      | 0.0106    | 0.0053    | 0.0093    | 0.0252      | 0                            | 0.251                    | 61.4         |
| evaluate     | 5.2       | 0.0041    | 0.0026    | 0.0047    | 0.0114      | 0                            | 0.018                    | 46.9         |

