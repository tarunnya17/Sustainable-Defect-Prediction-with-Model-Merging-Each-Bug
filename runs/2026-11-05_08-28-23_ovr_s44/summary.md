# Results: `runs/2026-11-05_08-28-23_ovr_s44` (one-vs-rest specialists, 1 'not mine' row per own row)

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1). The joint model learns all 3 labels on all rows. Input `edit`, start `models/base` (shared 3-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 44.

| model                                        | loss                  | training rows A / B / Other   | rows   | epochs run   | best epoch   | early stopping on   | best value   | minutes   |
|:---------------------------------------------|:----------------------|:------------------------------|:-------|:-------------|:-------------|:--------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 1,935 / 4,513         | 12,896 | 13           | 8            | val own-class AUC   | 0.9985       | 16.2      |
| Specialist B (is it B?)                      | binary CE on output 1 | 1,883 / 5,910 / 4,027         | 11,820 | 10           | 5            | val own-class AUC   | 0.9932       | 12.1      |
| Joint baseline (all training rows, 3 labels) | 3-class cross-entropy | 6,448 / 5,910 / 13,787        | 26,145 | 18           | 13           | val macro-F1        | 0.9856       | 44.5      |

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

<details><summary>Joint baseline (all training rows, 3 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.7655       | 0.8884         |
| 2       | 0.1783       | 0.974          |
| 3       | 0.0762       | 0.9746         |
| 4       | 0.0423       | 0.9798         |
| 5       | 0.0255       | 0.9799         |
| 6       | 0.0188       | 0.9809         |
| 7       | 0.0161       | 0.9754         |
| 8       | 0.015        | 0.9783         |
| 9       | 0.0114       | 0.9796         |
| 10      | 0.0105       | 0.9813         |
| 11      | 0.0078       | 0.9819         |
| 12      | 0.0067       | 0.982          |
| 13      | 0.007        | 0.9856         |
| 14      | 0.0066       | 0.9794         |
| 15      | 0.0046       | 0.9832         |
| 16      | 0.0055       | 0.9822         |
| 17      | 0.0046       | 0.9827         |
| 18      | 0.0041       | 0.9823         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   | G2   | Platt [coef, intercept]   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:--------------------|:-----|:--------------------------|
| Specialist A (is it A?) | 0.9985          | 0.9997                    | pass | 0.9699      | 0.9893   | 0.9795 | 0.989           | 0.021           | 0.004               | pass | 0.916, -1.205             |
| Specialist B (is it B?) | 0.9932          | 0.9935                    | pass | 0.9143      | 0.9450   | 0.9294 | 0.011           | 0.945           | 0.033               | pass | 0.715, -1.076             |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads outputs 0 (A) and 1 (B) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B and p_Other = (1 − p_A)(1 − p_B) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.8363         | 0.7167                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 1.0              | 0.9393         | 0.8907                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.2, lambda 2.0 | 0.9493         | 0.7804                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.5 | 0.9446         | 0.8120                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 3.1e-02, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 3.1e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 3.1e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.2347 | 0.4534 | 0.6782 | 0.7762 | 0.8363 | 0.8820 | 0.9084 | 0.9223 | 0.9318 | 0.9393 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.4419 | 0.7134 | 0.8259 | 0.8850 | 0.9231 | 0.9425 |
| 0.2           | 0.6588 | 0.8192 | 0.8981 | 0.9309 | 0.9395 | 0.9493 |
| 0.3           | 0.7042 | 0.8480 | 0.9123 | 0.9338 | 0.9438 | 0.9473 |
| 0.5           | 0.7221 | 0.8553 | 0.9127 | 0.9346 | 0.9461 | 0.9370 |
| 0.7           | 0.7092 | 0.8436 | 0.9086 | 0.9296 | 0.9447 | 0.9377 |
| 1.0           | 0.6837 | 0.8174 | 0.8874 | 0.9212 | 0.9374 | 0.9444 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8284 | 0.9094 | 0.9390 | 0.9443 | 0.9289 | 0.6519 |
| 0.3           | 0.8087 | 0.9071 | 0.9353 | 0.9417 | 0.9397 | 0.8701 |
| 0.5           | 0.7793 | 0.8894 | 0.9268 | 0.9427 | 0.9446 | 0.9088 |
| 0.7           | 0.7455 | 0.8661 | 0.9172 | 0.9385 | 0.9425 | 0.9306 |
| 0.9           | 0.7037 | 0.8308 | 0.8985 | 0.9250 | 0.9403 | 0.9423 |

## Test results (7615 rows: A 1517, B 1644, Other 4454)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9959          | 0.9463      | 0.9750   | 0.9604 | 0.975           | 0.049           | 0.001               |
| Specialist B (is it B?) | 0.9741          | 0.8968      | 0.8564   | 0.8762 | 0.019           | 0.856           | 0.030               |

3-class models. Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                               | 0.5849     | 0.1950            | 0.3333         | 0.2460 [0.243, 0.249] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                 | 0.7136     | 0.6802            | 0.6147         | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | -0.3390 [-0.352, -0.327]       | –                                 |
| CodeBERT, no fine-tuning                     | 0.1992     | 0.0664            | 0.3333         | 0.1107 [0.107, 0.115] | 0.4918 [0.482, 0.501] | -0.8657 [-0.871, -0.860]       | –                                 |
| Joint baseline (all training rows, 3 labels) | 0.9795     | 0.9804            | 0.9728         | 0.9764 [0.973, 0.980] | 0.9936 [0.992, 0.995] | –                              | –                                 |
| Ensemble: both specialists run separately    | 0.9429     | 0.9376            | 0.9284         | 0.9324 [0.926, 0.939] | 0.9858 [0.984, 0.988] | -0.0440 [-0.050, -0.038]       | –                                 |
| Merged: weight average (mergekit linear)     | 0.8403     | 0.8855            | 0.7542         | 0.7987 [0.788, 0.808] | 0.9248 [0.920, 0.930] | -0.1777 [-0.188, -0.169]       | -0.1338 [-0.144, -0.124]          |
| Merged: task arithmetic                      | 0.9058     | 0.9316            | 0.8620         | 0.8906 [0.883, 0.898] | 0.9580 [0.953, 0.962] | -0.0858 [-0.093, -0.079]       | -0.0418 [-0.049, -0.035]          |
| Merged: TIES (headline)                      | 0.9181     | 0.9326            | 0.8816         | 0.9029 [0.895, 0.910] | 0.9641 [0.959, 0.968] | -0.0735 [-0.080, -0.067]       | -0.0295 [-0.036, -0.023]          |
| Merged: DARE-TIES                            | 0.9115     | 0.9240            | 0.8764         | 0.8971 [0.890, 0.905] | 0.9636 [0.959, 0.968] | -0.0793 [-0.086, -0.072]       | -0.0353 [-0.042, -0.028]          |

**G3** (headline merge at most 0.02 macro-F1 below the ensemble): Δ -0.0295 → **FAIL**.

What the calibration adds:

| model                                     | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:------------------------------------------|:----------------------------------------|:----------------------|
| Ensemble: both specialists run separately | 0.9327                                  | 0.9324                |
| Merged: weight average (mergekit linear)  | 0.6974                                  | 0.7987                |
| Merged: task arithmetic                   | 0.8637                                  | 0.8906                |
| Merged: TIES                              | 0.7856                                  | 0.9029                |
| Merged: DARE-TIES                         | 0.7953                                  | 0.8971                |

Per class, precision:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 0.5849  |
| TF-IDF + logistic regression                 | 0.6462 | 0.6520 | 0.7424  |
| CodeBERT, no fine-tuning                     | 0.1992 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9837 | 0.9796 | 0.9781  |
| Ensemble: both specialists run separately    | 0.9499 | 0.9122 | 0.9507  |
| Merged: weight average (mergekit linear)     | 0.9189 | 0.9310 | 0.8065  |
| Merged: task arithmetic                      | 0.9896 | 0.9276 | 0.8776  |
| Merged: TIES                                 | 0.9680 | 0.9295 | 0.9002  |
| Merged: DARE-TIES                            | 0.9793 | 0.8966 | 0.8962  |

Per class, recall:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 1.0000  |
| TF-IDF + logistic regression                 | 0.4997 | 0.4672 | 0.8774  |
| CodeBERT, no fine-tuning                     | 1.0000 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9941 | 0.9325 | 0.9919  |
| Ensemble: both specialists run separately    | 0.9750 | 0.8406 | 0.9697  |
| Merged: weight average (mergekit linear)     | 0.6869 | 0.5912 | 0.9845  |
| Merged: task arithmetic                      | 0.8794 | 0.7251 | 0.9816  |
| Merged: TIES                                 | 0.9163 | 0.7464 | 0.9820  |
| Merged: DARE-TIES                            | 0.9024 | 0.7543 | 0.9726  |

Per class, f1:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 0.7381  |
| TF-IDF + logistic regression                 | 0.5636 | 0.5443 | 0.8043  |
| CodeBERT, no fine-tuning                     | 0.3322 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9889 | 0.9554 | 0.9850  |
| Ensemble: both specialists run separately    | 0.9623 | 0.8750 | 0.9601  |
| Merged: weight average (mergekit linear)     | 0.7861 | 0.7232 | 0.8867  |
| Merged: task arithmetic                      | 0.9312 | 0.8139 | 0.9267  |
| Merged: TIES                                 | 0.9414 | 0.8279 | 0.9393  |
| Merged: DARE-TIES                            | 0.9393 | 0.8193 | 0.9328  |

Per class, auc:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                 | 0.8817 | 0.8249 | 0.8542  |
| CodeBERT, no fine-tuning                     | 0.5416 | 0.4337 | 0.5003  |
| Joint baseline (all training rows, 3 labels) | 0.9996 | 0.9847 | 0.9966  |
| Ensemble: both specialists run separately    | 0.9973 | 0.9744 | 0.9859  |
| Merged: weight average (mergekit linear)     | 0.9407 | 0.9041 | 0.9295  |
| Merged: task arithmetic                      | 0.9547 | 0.9512 | 0.9680  |
| Merged: TIES                                 | 0.9620 | 0.9656 | 0.9648  |
| Merged: DARE-TIES                            | 0.9611 | 0.9639 | 0.9658  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[1517, 0, 0], [1644, 0, 0], [4454, 0, 0]]`
- Joint baseline (all training rows, 3 labels): `[[1508, 1, 8], [20, 1533, 91], [5, 31, 4418]]`
- Ensemble: both specialists run separately: `[[1479, 0, 38], [76, 1382, 186], [2, 133, 4319]]`
- Merged: weight average (mergekit linear): `[[1042, 16, 459], [79, 972, 593], [13, 56, 4385]]`
- Merged: task arithmetic: `[[1334, 12, 171], [13, 1192, 439], [1, 81, 4372]]`
- Merged: TIES: `[[1390, 19, 108], [40, 1227, 377], [6, 74, 4374]]`
- Merged: DARE-TIES: `[[1369, 27, 121], [23, 1240, 381], [6, 116, 4332]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 7.273   | 7.437   | 12.600      | 0.066           | 0.168               | 0.161               | 0.225                   | 0.375                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage    | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:---------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check    | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.019                    | 16.6         |
| joint    | 44.5      | 0.0528    | 0.0223    | 0.0401    | 0.1151      | 0                            | 0.046                    | 71.2         |
| spec_a   | 16.2      | 0.0192    | 0.0081    | 0.0146    | 0.0419      | 0                            | 0.167                    | 70.9         |
| spec_b   | 12.0      | 0.0142    | 0.0060    | 0.0108    | 0.0310      | 0                            | 0.127                    | 70.8         |
| merge    | 9.8       | 0.0102    | 0.0050    | 0.0088    | 0.0240      | 0                            | 0.059                    | 62.5         |
| evaluate | 7.0       | 0.0048    | 0.0048    | 0.0063    | 0.0158      | 0                            | 0.018                    | 41.1         |

