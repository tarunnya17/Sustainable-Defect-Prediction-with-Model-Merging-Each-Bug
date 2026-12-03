# Results: `runs/2026-11-18_16-42-20_ovr_k3_s44` (one-vs-rest specialists, 1 'not mine' row per own row)

k = 3, **overlapped** setting (`reports/k3_settings_rationale.md`). Classes: A, B, C, Other. Taken from other runs: Specialist A from `runs/2026-11-05_08-28-23_ovr_s44`; Specialist B from `runs/2026-11-05_08-28-23_ovr_s44`.

## Data and split

| split   | A    | B    | C    | Other   | rows   |
|:--------|:-----|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 3328 | 10459   | 26145  |
| val     | 652  | 655  | 323  | 1208    | 2838   |
| test    | 1517 | 1644 | 907  | 3547    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1, C: output 2). The joint model learns all 4 labels on all rows. Input `edit`, start `models/base` (shared 4-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 44.

| model                                        | loss                  | training rows A / B / C / Other   | rows   | epochs run   | best epoch   | early stopping on   | taken from                       | best value   | minutes   |
|:---------------------------------------------|:----------------------|:----------------------------------|:-------|:-------------|:-------------|:--------------------|:---------------------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 1,935 / 1,090 / 3,423     | 12,896 | 13           | 8            | val own-class AUC   | runs/2026-11-05_08-28-23_ovr_s44 | 0.9985       | 16.2      |
| Specialist B (is it B?)                      | binary CE on output 1 | 1,883 / 5,910 / 972 / 3,055       | 11,820 | 10           | 5            | val own-class AUC   | runs/2026-11-05_08-28-23_ovr_s44 | 0.9932       | 12.1      |
| Specialist C (is it C?)                      | binary CE on output 2 | 940 / 862 / 3,328 / 1,526         | 6,656  | 9            | 4            | val own-class AUC   | –                                | 0.9994       | 6.4       |
| Joint baseline (all training rows, 4 labels) | 3-class cross-entropy | 6,448 / 5,910 / 3,328 / 10,459    | 26,145 | 10           | 5            | val macro-F1        | –                                | 0.9820       | 24.8      |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.5773       | 0.9551        |
| 2       | 0.1633       | 0.9943        |
| 3       | 0.0558       | 0.9983        |
| 4       | 0.0282       | 0.9984        |
| 5       | 0.0209       | 0.9971        |
| 6       | 0.0128       | 0.9975        |
| 7       | 0.0141       | 0.9984        |
| 8       | 0.0115       | 0.9985        |
| 9       | 0.0108       | 0.9981        |
| 10      | 0.0109       | 0.9977        |
| 11      | 0.0113       | 0.9984        |
| 12      | 0.0097       | 0.9964        |
| 13      | 0.0081       | 0.9984        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.6013       | 0.9352        |
| 2       | 0.2838       | 0.9813        |
| 3       | 0.1481       | 0.9841        |
| 4       | 0.0854       | 0.9883        |
| 5       | 0.0551       | 0.9932        |
| 6       | 0.0374       | 0.9915        |
| 7       | 0.0253       | 0.9914        |
| 8       | 0.0199       | 0.99          |
| 9       | 0.0214       | 0.9907        |
| 10      | 0.0211       | 0.9894        |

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
| Specialist A (is it A?) | 0.9985          | 0.9965                    | pass | 0.9699      | 0.9893   | 0.9795 | 0.989           | 0.021           | 0.000           | 0.005               | pass | 0.916, -1.205             | 1090 / 323                                 |
| Specialist B (is it B?) | 0.9933          | 0.9963                    | pass | 0.9143      | 0.9450   | 0.9294 | 0.011           | 0.945           | 0.028           | 0.035               | pass | 0.715, -1.076             | 972 / 323                                  |
| Specialist C (is it C?) | 0.9994          | 0.9999                    | pass | 0.9119      | 0.9938   | 0.9511 | 0.002           | 0.008           | 0.994           | 0.021               | pass | 3.201, -13.495            | – (own class)                              |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads the own outputs (0 = A, 1 = B, 2 = C) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B, p_C and p_Other = (1 − p_A)(1 − p_B)(1 − p_C) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation     | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:-------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5        | 0.8008         | 0.5876                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.9               | 0.8958         | 0.5364                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.1, lambda 2.0  | 0.9078         | 0.5265                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.25 | 0.8923         | 0.5089                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 3.1e-02, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 3.1e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 3.1e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1700 | 0.5200 | 0.7544 | 0.8446 | 0.8735 | 0.8790 | 0.8834 | 0.8914 | 0.8958 | 0.8936 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.4603 | 0.7447 | 0.8419 | 0.8707 | 0.8901 | 0.9078 |
| 0.2           | 0.6426 | 0.8359 | 0.8740 | 0.8944 | 0.9053 | 0.8871 |
| 0.3           | 0.6827 | 0.8521 | 0.8784 | 0.9001 | 0.8934 | 0.8310 |
| 0.5           | 0.6758 | 0.8448 | 0.8758 | 0.8852 | 0.8774 | 0.7789 |
| 0.7           | 0.6371 | 0.8337 | 0.8685 | 0.8807 | 0.8739 | 0.8158 |
| 1.0           | 0.5787 | 0.7955 | 0.8539 | 0.8714 | 0.8796 | 0.8680 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8614 | 0.8831 | 0.8858 | 0.8533 | 0.7163 | 0.1928 |
| 0.3           | 0.8408 | 0.8729 | 0.8862 | 0.8921 | 0.8735 | 0.5716 |
| 0.5           | 0.7995 | 0.8685 | 0.8892 | 0.8923 | 0.8918 | 0.7678 |
| 0.7           | 0.7138 | 0.8544 | 0.8771 | 0.8915 | 0.8849 | 0.8402 |
| 0.9           | 0.6108 | 0.8172 | 0.8636 | 0.8770 | 0.8829 | 0.8668 |

## Test results (7615 rows: A 1517, B 1644, C 907, Other 3547)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9959          | 0.9463      | 0.9750   | 0.9604 | 0.975           | 0.049           | 0.000           | 0.001               |
| Specialist B (is it B?) | 0.9741          | 0.8968      | 0.8564   | 0.8762 | 0.019           | 0.856           | 0.024           | 0.031               |
| Specialist C (is it C?) | 0.9993          | 0.9569      | 0.9779   | 0.9673 | 0.001           | 0.006           | 0.978           | 0.008               |

4-class models. Macro = unweighted mean over A, B, C, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| CodeBERT, no fine-tuning                     | 0.1694     | 0.0911            | 0.2922         | 0.1303 [0.124, 0.136] | 0.5133 [0.504, 0.522] | -0.8364 [-0.843, -0.829]       |
| Joint baseline (all training rows, 4 labels) | 0.9638     | 0.9772            | 0.9585         | 0.9666 [0.963, 0.971] | 0.9975 [0.997, 0.998] | –                              |
| Merged: weight average (mergekit linear)     | 0.7639     | 0.8350            | 0.7135         | 0.7507 [0.741, 0.760] | 0.9125 [0.908, 0.917] | -0.2160 [-0.226, -0.206]       |
| Merged: task arithmetic                      | 0.8559     | 0.8988            | 0.8284         | 0.8566 [0.848, 0.864] | 0.9484 [0.944, 0.952] | -0.1100 [-0.118, -0.103]       |
| Merged: TIES (headline)                      | 0.8684     | 0.9077            | 0.8429         | 0.8697 [0.862, 0.877] | 0.9558 [0.952, 0.960] | -0.0970 [-0.104, -0.090]       |
| Merged: DARE-TIES                            | 0.8604     | 0.9017            | 0.8269         | 0.8573 [0.849, 0.865] | 0.9478 [0.943, 0.952] | -0.1093 [-0.117, -0.102]       |

What the calibration adds:

| model                                    | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:-----------------------------------------|:----------------------------------------|:----------------------|
| Merged: weight average (mergekit linear) | 0.5209                                  | 0.7507                |
| Merged: task arithmetic                  | 0.5428                                  | 0.8566                |
| Merged: TIES                             | 0.5191                                  | 0.8697                |
| Merged: DARE-TIES                        | 0.5032                                  | 0.8573                |

Per class, precision:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2221 | 0.0000 | 0.1425 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9868 | 0.9840 | 1.0000 | 0.9380  |
| Merged: weight average (mergekit linear)     | 0.8681 | 0.8107 | 0.9596 | 0.7015  |
| Merged: task arithmetic                      | 0.9908 | 0.8787 | 0.9298 | 0.7958  |
| Merged: TIES                                 | 0.9901 | 0.8880 | 0.9439 | 0.8089  |
| Merged: DARE-TIES                            | 0.9943 | 0.9044 | 0.9099 | 0.7984  |

Per class, recall:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.3771 | 0.0000 | 0.7916 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9875 | 0.8625 | 0.9901 | 0.9938  |
| Merged: weight average (mergekit linear)     | 0.4944 | 0.5730 | 0.8379 | 0.9487  |
| Merged: task arithmetic                      | 0.7805 | 0.7226 | 0.8622 | 0.9484  |
| Merged: TIES                                 | 0.8589 | 0.7092 | 0.8534 | 0.9501  |
| Merged: DARE-TIES                            | 0.7989 | 0.7427 | 0.8126 | 0.9535  |

Per class, f1:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2796 | 0.0000 | 0.2415 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.9871 | 0.9193 | 0.9950 | 0.9651  |
| Merged: weight average (mergekit linear)     | 0.6300 | 0.6714 | 0.8946 | 0.8066  |
| Merged: task arithmetic                      | 0.8732 | 0.7931 | 0.8947 | 0.8654  |
| Merged: TIES                                 | 0.9199 | 0.7886 | 0.8964 | 0.8738  |
| Merged: DARE-TIES                            | 0.8860 | 0.8156 | 0.8585 | 0.8691  |

Per class, auc:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.5414 | 0.4345 | 0.5778 | 0.4997  |
| Joint baseline (all training rows, 4 labels) | 0.9985 | 0.9944 | 1.0000 | 0.9969  |
| Merged: weight average (mergekit linear)     | 0.8896 | 0.8684 | 0.9937 | 0.8982  |
| Merged: task arithmetic                      | 0.9368 | 0.9410 | 0.9911 | 0.9245  |
| Merged: TIES                                 | 0.9441 | 0.9503 | 0.9961 | 0.9329  |
| Merged: DARE-TIES                            | 0.9410 | 0.9480 | 0.9880 | 0.9143  |

Confusion matrices (rows = true A, B, C, Other; columns = predicted A, B, C, Other):

- CodeBERT, no fine-tuning: `[[572, 0, 945, 0], [578, 0, 1066, 0], [189, 0, 718, 0], [1236, 0, 2311, 0]]`
- Joint baseline (all training rows, 4 labels): `[[1498, 1, 0, 18], [20, 1418, 0, 206], [0, 0, 898, 9], [0, 22, 0, 3525]]`
- Merged: weight average (mergekit linear): `[[750, 101, 2, 664], [64, 942, 2, 636], [7, 8, 760, 132], [43, 111, 28, 3365]]`
- Merged: task arithmetic: `[[1184, 33, 0, 300], [11, 1188, 0, 445], [0, 7, 782, 118], [0, 124, 59, 3364]]`
- Merged: TIES: `[[1303, 10, 0, 204], [13, 1166, 6, 459], [0, 0, 774, 133], [0, 137, 40, 3370]]`
- Merged: DARE-TIES: `[[1212, 27, 0, 278], [7, 1221, 4, 412], [0, 6, 737, 164], [0, 96, 69, 3382]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_C‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_C)   | cos(τ_B, τ_C)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_C, τ_joint)   | cos(τ_A+τ_B+τ_C, τ_joint)   | opposite signs, A vs B   | opposite signs, A vs C   | opposite signs, B vs C   |
|:--------|:--------|:--------|:------------|:----------------|:----------------|:----------------|:--------------------|:--------------------|:--------------------|:----------------------------|:-------------------------|:-------------------------|:-------------------------|
| 7.273   | 7.437   | 4.619   | 9.886       | 0.066           | 0.056           | 0.071           | 0.166               | 0.169               | 0.165               | 0.268                       | 0.375                    | 0.375                    | 0.373                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage        | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:-------------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check        | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.017                    | 16.5         |
| adopt_spec_a | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.031                    | 55.0         |
| adopt_spec_b | 0.1       | 0.0001    | 0.0001    | 0.0001    | 0.0003      | 0                            | 0.089                    | 54.1         |
| spec_c       | 6.4       | 0.0075    | 0.0032    | 0.0058    | 0.0165      | 0                            | 0.121                    | 70.3         |
| joint        | 24.8      | 0.0294    | 0.0124    | 0.0223    | 0.0642      | 0                            | 0.047                    | 71.2         |
| merge        | 10.0      | 0.0104    | 0.0051    | 0.0090    | 0.0245      | 0                            | 0.256                    | 62.1         |
| evaluate     | 5.2       | 0.0041    | 0.0026    | 0.0047    | 0.0114      | 0                            | 0.017                    | 46.8         |

