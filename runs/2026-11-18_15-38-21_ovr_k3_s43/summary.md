# Results: `runs/2026-11-18_15-38-21_ovr_k3_s43` (one-vs-rest specialists, 1 'not mine' row per own row)

k = 3, **overlapped** setting (`reports/k3_settings_rationale.md`). Classes: A, B, C, Other. Taken from other runs: Specialist A from `runs/2026-11-05_06-46-59_ovr_s43`; Specialist B from `runs/2026-11-05_06-46-59_ovr_s43`.

## Data and split

| split   | A    | B    | C    | Other   | rows   |
|:--------|:-----|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 3328 | 10459   | 26145  |
| val     | 652  | 655  | 323  | 1208    | 2838   |
| test    | 1517 | 1644 | 907  | 3547    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1, C: output 2). The joint model learns all 4 labels on all rows. Input `edit`, start `models/base` (shared 4-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 43.

| model                                        | loss                  | training rows A / B / C / Other   | rows   | epochs run   | best epoch   | early stopping on   | taken from                       | best value   | minutes   |
|:---------------------------------------------|:----------------------|:----------------------------------|:-------|:-------------|:-------------|:--------------------|:---------------------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 1,935 / 1,090 / 3,423     | 12,896 | 10           | 5            | val own-class AUC   | runs/2026-11-05_06-46-59_ovr_s43 | 0.9983       | 12.6      |
| Specialist B (is it B?)                      | binary CE on output 1 | 1,883 / 5,910 / 972 / 3,055       | 11,820 | 9            | 4            | val own-class AUC   | runs/2026-11-05_06-46-59_ovr_s43 | 0.9908       | 10.8      |
| Specialist C (is it C?)                      | binary CE on output 2 | 940 / 862 / 3,328 / 1,526         | 6,656  | 8            | 3            | val own-class AUC   | –                                | 0.9985       | 5.7       |
| Joint baseline (all training rows, 4 labels) | 3-class cross-entropy | 6,448 / 5,910 / 3,328 / 10,459    | 26,145 | 12           | 7            | val macro-F1        | –                                | 0.9857       | 29.7      |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5788       | 0.9468        |
| 2       | 0.1811       | 0.994         |
| 3       | 0.0654       | 0.997         |
| 4       | 0.034        | 0.998         |
| 5       | 0.0221       | 0.9983        |
| 6       | 0.0157       | 0.9975        |
| 7       | 0.0158       | 0.998         |
| 8       | 0.015        | 0.9981        |
| 9       | 0.0137       | 0.9971        |
| 10      | 0.0113       | 0.9959        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5884       | 0.9438        |
| 2       | 0.2679       | 0.9851        |
| 3       | 0.1373       | 0.978         |
| 4       | 0.0887       | 0.9908        |
| 5       | 0.054        | 0.9902        |
| 6       | 0.0315       | 0.9895        |
| 7       | 0.0218       | 0.9868        |
| 8       | 0.0237       | 0.9904        |
| 9       | 0.0212       | 0.9878        |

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
| Specialist A (is it A?) | 0.9983          | 0.9980                    | pass | 0.9818      | 0.9908   | 0.9863 | 0.991           | 0.014           | 0.000           | 0.002               | pass | 0.996, -1.047             | 1090 / 323                                 |
| Specialist B (is it B?) | 0.9908          | 0.9925                    | pass | 0.9664      | 0.8794   | 0.9209 | 0.003           | 0.879           | 0.006           | 0.013               | pass | 0.863, 0.004              | 972 / 323                                  |
| Specialist C (is it C?) | 0.9985          | 0.9998                    | pass | 0.9271      | 0.9845   | 0.9550 | 0.003           | 0.012           | 0.985           | 0.012               | pass | 1.168, -2.845             | – (own class)                              |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads the own outputs (0 = A, 1 = B, 2 = C) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B, p_C and p_Other = (1 − p_A)(1 − p_B)(1 − p_C) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.8093         | 0.6655                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.7              | 0.9190         | 0.8450                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.1, lambda 2.0 | 0.9407         | 0.8712                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.9, lambda 1.5 | 0.9273         | 0.8696                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1594 | 0.5438 | 0.7456 | 0.8559 | 0.8927 | 0.9143 | 0.9190 | 0.9175 | 0.9087 | 0.8884 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.3976 | 0.7602 | 0.8713 | 0.9132 | 0.9302 | 0.9407 |
| 0.2           | 0.6556 | 0.8586 | 0.9081 | 0.9353 | 0.9369 | 0.9346 |
| 0.3           | 0.6812 | 0.8746 | 0.9118 | 0.9294 | 0.9331 | 0.8971 |
| 0.5           | 0.6786 | 0.8660 | 0.9098 | 0.9228 | 0.9259 | 0.8508 |
| 0.7           | 0.6524 | 0.8476 | 0.9013 | 0.9208 | 0.9240 | 0.8767 |
| 1.0           | 0.5984 | 0.7965 | 0.8817 | 0.9100 | 0.9225 | 0.9180 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8816 | 0.9186 | 0.8982 | 0.8088 | 0.5633 | 0.2271 |
| 0.3           | 0.8549 | 0.9193 | 0.9267 | 0.9060 | 0.8064 | 0.4191 |
| 0.5           | 0.8086 | 0.8940 | 0.9226 | 0.9230 | 0.8987 | 0.5474 |
| 0.7           | 0.6984 | 0.8711 | 0.9121 | 0.9269 | 0.9222 | 0.8359 |
| 0.9           | 0.6280 | 0.8359 | 0.8906 | 0.9170 | 0.9273 | 0.9076 |

## Test results (7615 rows: A 1517, B 1644, C 907, Other 3547)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9985          | 0.9611      | 0.9776   | 0.9693 | 0.978           | 0.028           | 0.001           | 0.004               |
| Specialist B (is it B?) | 0.9624          | 0.9562      | 0.7165   | 0.8192 | 0.007           | 0.717           | 0.000           | 0.012               |
| Specialist C (is it C?) | 0.9931          | 0.9367      | 0.9791   | 0.9574 | 0.007           | 0.016           | 0.979           | 0.006               |

4-class models. Macro = unweighted mean over A, B, C, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| CodeBERT, no fine-tuning                     | 0.1694     | 0.0911            | 0.2922         | 0.1303 [0.124, 0.136] | 0.5133 [0.504, 0.522] | -0.8412 [-0.848, -0.835]       |
| Joint baseline (all training rows, 4 labels) | 0.9705     | 0.9758            | 0.9680         | 0.9714 [0.968, 0.975] | 0.9957 [0.995, 0.997] | –                              |
| Merged: weight average (mergekit linear)     | 0.7513     | 0.7930            | 0.7269         | 0.7500 [0.740, 0.761] | 0.8971 [0.891, 0.902] | -0.2214 [-0.232, -0.212]       |
| Merged: task arithmetic                      | 0.8709     | 0.8982            | 0.8663         | 0.8806 [0.873, 0.888] | 0.9595 [0.956, 0.963] | -0.0908 [-0.098, -0.084]       |
| Merged: TIES (headline)                      | 0.9052     | 0.9209            | 0.9062         | 0.9129 [0.906, 0.919] | 0.9685 [0.965, 0.972] | -0.0585 [-0.064, -0.052]       |
| Merged: DARE-TIES                            | 0.8869     | 0.9138            | 0.8761         | 0.8930 [0.886, 0.900] | 0.9651 [0.962, 0.968] | -0.0784 [-0.085, -0.072]       |

What the calibration adds:

| model                                    | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:-----------------------------------------|:----------------------------------------|:----------------------|
| Merged: weight average (mergekit linear) | 0.5572                                  | 0.7500                |
| Merged: task arithmetic                  | 0.8297                                  | 0.8806                |
| Merged: TIES                             | 0.8425                                  | 0.9129                |
| Merged: DARE-TIES                        | 0.8444                                  | 0.8930                |

Per class, precision:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2221 | 0.0000 | 0.1425 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9739 | 0.9808 | 0.9880 | 0.9603  |
| Merged: weight average (mergekit linear)     | 0.7268 | 0.8221 | 0.9163 | 0.7067  |
| Merged: task arithmetic                      | 0.9352 | 0.8374 | 0.9862 | 0.8342  |
| Merged: TIES                                 | 0.9767 | 0.8562 | 0.9692 | 0.8813  |
| Merged: DARE-TIES                            | 0.9746 | 0.8574 | 0.9761 | 0.8470  |

Per class, recall:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.3771 | 0.0000 | 0.7916 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9835 | 0.9033 | 0.9956 | 0.9896  |
| Merged: weight average (mergekit linear)     | 0.5788 | 0.5736 | 0.8809 | 0.8743  |
| Merged: task arithmetic                      | 0.8748 | 0.7330 | 0.9427 | 0.9149  |
| Merged: TIES                                 | 0.9413 | 0.7822 | 0.9713 | 0.9298  |
| Merged: DARE-TIES                            | 0.9110 | 0.7609 | 0.9008 | 0.9315  |

Per class, f1:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2796 | 0.0000 | 0.2415 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9787 | 0.9405 | 0.9918 | 0.9747  |
| Merged: weight average (mergekit linear)     | 0.6444 | 0.6757 | 0.8983 | 0.7816  |
| Merged: task arithmetic                      | 0.9040 | 0.7817 | 0.9639 | 0.8727  |
| Merged: TIES                                 | 0.9587 | 0.8175 | 0.9703 | 0.9049  |
| Merged: DARE-TIES                            | 0.9417 | 0.8063 | 0.9369 | 0.8872  |

Per class, auc:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.5414 | 0.4345 | 0.5778 | 0.4997  |
| Joint baseline (all training rows, 4 labels) | 0.9981 | 0.9884 | 0.9984 | 0.9980  |
| Merged: weight average (mergekit linear)     | 0.8878 | 0.8515 | 0.9937 | 0.8555  |
| Merged: task arithmetic                      | 0.9782 | 0.9323 | 0.9995 | 0.9279  |
| Merged: TIES                                 | 0.9878 | 0.9331 | 0.9994 | 0.9538  |
| Merged: DARE-TIES                            | 0.9843 | 0.9433 | 0.9982 | 0.9347  |

Confusion matrices (rows = true A, B, C, Other; columns = predicted A, B, C, Other):

- CodeBERT, no fine-tuning: `[[572, 0, 945, 0], [578, 0, 1066, 0], [189, 0, 718, 0], [1236, 0, 2311, 0]]`
- Joint baseline (all training rows, 4 labels): `[[1492, 3, 0, 22], [40, 1485, 0, 119], [0, 0, 903, 4], [0, 26, 11, 3510]]`
- Merged: weight average (mergekit linear): `[[878, 65, 3, 571], [61, 943, 24, 616], [4, 4, 799, 100], [265, 135, 46, 3101]]`
- Merged: task arithmetic: `[[1327, 23, 0, 167], [10, 1205, 0, 429], [2, 1, 855, 49], [80, 210, 12, 3245]]`
- Merged: TIES: `[[1428, 3, 0, 86], [14, 1286, 12, 332], [0, 0, 881, 26], [20, 213, 16, 3298]]`
- Merged: DARE-TIES: `[[1382, 10, 0, 125], [9, 1251, 0, 384], [1, 1, 817, 88], [26, 197, 20, 3304]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_C‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_C)   | cos(τ_B, τ_C)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_C, τ_joint)   | cos(τ_A+τ_B+τ_C, τ_joint)   | opposite signs, A vs B   | opposite signs, A vs C   | opposite signs, B vs C   |
|:--------|:--------|:--------|:------------|:----------------|:----------------|:----------------|:--------------------|:--------------------|:--------------------|:----------------------------|:-------------------------|:-------------------------|:-------------------------|
| 6.768   | 6.723   | 4.093   | 11.151      | 0.064           | 0.048           | 0.070           | 0.138               | 0.164               | 0.146               | 0.240                       | 0.376                    | 0.378                    | 0.374                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage        | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:-------------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check        | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.021                    | 16.8         |
| adopt_spec_a | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.01                     | 55.3         |
| adopt_spec_b | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.008                    | 53.6         |
| joint        | 29.7      | 0.0352    | 0.0148    | 0.0267    | 0.0767      | 0                            | 0.061                    | 71.2         |
| spec_c       | 5.7       | 0.0067    | 0.0029    | 0.0051    | 0.0147      | 0                            | 0.064                    | 70.3         |
| merge        | 10.3      | 0.0105    | 0.0053    | 0.0092    | 0.0250      | 0                            | 0.257                    | 61.5         |
| evaluate     | 5.3       | 0.0041    | 0.0026    | 0.0047    | 0.0115      | 0                            | 0.018                    | 46.9         |

