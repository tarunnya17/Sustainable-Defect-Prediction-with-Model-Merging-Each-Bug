# Results: `runs/2026-11-05_06-46-59_ovr_s43` (one-vs-rest specialists, 1 'not mine' row per own row)

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1). The joint model learns all 3 labels on all rows. Input `edit`, start `models/base` (shared 3-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 43.

| model                                        | loss                  | training rows A / B / Other   | rows   | epochs run   | best epoch   | early stopping on   | best value   | minutes   |
|:---------------------------------------------|:----------------------|:------------------------------|:-------|:-------------|:-------------|:--------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 1,935 / 4,513         | 12,896 | 10           | 5            | val own-class AUC   | 0.9983       | 12.6      |
| Specialist B (is it B?)                      | binary CE on output 1 | 1,883 / 5,910 / 4,027         | 11,820 | 9            | 4            | val own-class AUC   | 0.9908       | 10.8      |
| Joint baseline (all training rows, 3 labels) | 3-class cross-entropy | 6,448 / 5,910 / 13,787        | 26,145 | 20           | 19           | val macro-F1        | 0.9888       | 49.5      |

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

<details><summary>Joint baseline (all training rows, 3 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.7638       | 0.8852         |
| 2       | 0.1791       | 0.9636         |
| 3       | 0.0765       | 0.9784         |
| 4       | 0.0427       | 0.9808         |
| 5       | 0.0286       | 0.9792         |
| 6       | 0.0208       | 0.9845         |
| 7       | 0.0172       | 0.9818         |
| 8       | 0.0103       | 0.9773         |
| 9       | 0.0153       | 0.9773         |
| 10      | 0.0092       | 0.9857         |
| 11      | 0.0093       | 0.9833         |
| 12      | 0.0074       | 0.9853         |
| 13      | 0.0062       | 0.9856         |
| 14      | 0.0063       | 0.9826         |
| 15      | 0.0039       | 0.9881         |
| 16      | 0.0041       | 0.9857         |
| 17      | 0.0041       | 0.9875         |
| 18      | 0.0042       | 0.9845         |
| 19      | 0.0033       | 0.9888         |
| 20      | 0.0034       | 0.9869         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   | G2   | Platt [coef, intercept]   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:--------------------|:-----|:--------------------------|
| Specialist A (is it A?) | 0.9983          | 0.9983                    | pass | 0.9818      | 0.9908   | 0.9863 | 0.991           | 0.014           | 0.002               | pass | 0.997, -1.059             |
| Specialist B (is it B?) | 0.9908          | 0.9984                    | pass | 0.9664      | 0.8794   | 0.9209 | 0.003           | 0.879           | 0.012               | pass | 0.863, 0.004              |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads outputs 0 (A) and 1 (B) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B and p_Other = (1 − p_A)(1 − p_B) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.8808         | 0.8279                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 1.0              | 0.9471         | 0.8854                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.5 | 0.9538         | 0.8851                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.9, lambda 1.5 | 0.9528         | 0.8971                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 6.2e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.2336 | 0.4720 | 0.7020 | 0.8194 | 0.8815 | 0.9163 | 0.9336 | 0.9425 | 0.9444 | 0.9471 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.4287 | 0.7185 | 0.8704 | 0.9190 | 0.9344 | 0.9451 |
| 0.2           | 0.6725 | 0.8744 | 0.9258 | 0.9449 | 0.9490 | 0.9502 |
| 0.3           | 0.7416 | 0.8965 | 0.9384 | 0.9468 | 0.9500 | 0.9361 |
| 0.5           | 0.7810 | 0.9032 | 0.9415 | 0.9486 | 0.9538 | 0.8931 |
| 0.7           | 0.7639 | 0.8966 | 0.9355 | 0.9485 | 0.9534 | 0.9015 |
| 1.0           | 0.7205 | 0.8784 | 0.9267 | 0.9449 | 0.9528 | 0.9365 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8731 | 0.9317 | 0.9384 | 0.9190 | 0.7962 | 0.3749 |
| 0.3           | 0.8599 | 0.9312 | 0.9461 | 0.9409 | 0.8991 | 0.4365 |
| 0.5           | 0.8328 | 0.9201 | 0.9428 | 0.9497 | 0.9344 | 0.6077 |
| 0.7           | 0.7990 | 0.9039 | 0.9415 | 0.9503 | 0.9452 | 0.8221 |
| 0.9           | 0.7461 | 0.8871 | 0.9324 | 0.9479 | 0.9528 | 0.9120 |

## Test results (7615 rows: A 1517, B 1644, Other 4454)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9985          | 0.9611      | 0.9776   | 0.9693 | 0.978           | 0.028           | 0.003               |
| Specialist B (is it B?) | 0.9623          | 0.9562      | 0.7165   | 0.8192 | 0.007           | 0.717           | 0.010               |

3-class models. Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                               | 0.5849     | 0.1950            | 0.3333         | 0.2460 [0.243, 0.249] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                 | 0.7136     | 0.6802            | 0.6147         | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | -0.3352 [-0.348, -0.324]       | –                                 |
| CodeBERT, no fine-tuning                     | 0.1992     | 0.0664            | 0.3333         | 0.1107 [0.107, 0.115] | 0.4918 [0.482, 0.501] | -0.8619 [-0.868, -0.856]       | –                                 |
| Joint baseline (all training rows, 3 labels) | 0.9758     | 0.9818            | 0.9648         | 0.9726 [0.969, 0.976] | 0.9966 [0.995, 0.998] | –                              | –                                 |
| Ensemble: both specialists run separately    | 0.9265     | 0.9439            | 0.8931         | 0.9119 [0.905, 0.919] | 0.9810 [0.979, 0.983] | -0.0608 [-0.067, -0.054]       | –                                 |
| Merged: weight average (mergekit linear)     | 0.8531     | 0.8606            | 0.8096         | 0.8311 [0.822, 0.839] | 0.9287 [0.924, 0.934] | -0.1416 [-0.150, -0.134]       | -0.0808 [-0.089, -0.073]          |
| Merged: task arithmetic                      | 0.9190     | 0.9236            | 0.8979         | 0.9098 [0.903, 0.916] | 0.9605 [0.956, 0.965] | -0.0629 [-0.070, -0.057]       | -0.0021 [-0.008, +0.004]          |
| Merged: TIES (headline)                      | 0.9237     | 0.9289            | 0.9007         | 0.9134 [0.906, 0.920] | 0.9634 [0.959, 0.967] | -0.0592 [-0.066, -0.053]       | +0.0015 [-0.005, +0.007]          |
| Merged: DARE-TIES                            | 0.9223     | 0.9274            | 0.8998         | 0.9124 [0.905, 0.919] | 0.9624 [0.958, 0.966] | -0.0602 [-0.067, -0.054]       | +0.0005 [-0.005, +0.006]          |

**G3** (headline merge at most 0.02 macro-F1 below the ensemble): Δ +0.0015 → **pass**.

What the calibration adds:

| model                                     | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:------------------------------------------|:----------------------------------------|:----------------------|
| Ensemble: both specialists run separately | 0.9120                                  | 0.9119                |
| Merged: weight average (mergekit linear)  | 0.7931                                  | 0.8311                |
| Merged: task arithmetic                   | 0.8580                                  | 0.9098                |
| Merged: TIES                              | 0.8575                                  | 0.9134                |
| Merged: DARE-TIES                         | 0.8600                                  | 0.9124                |

Per class, precision:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 0.5849  |
| TF-IDF + logistic regression                 | 0.6462 | 0.6520 | 0.7424  |
| CodeBERT, no fine-tuning                     | 0.1992 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9901 | 0.9881 | 0.9671  |
| Ensemble: both specialists run separately    | 0.9629 | 0.9632 | 0.9057  |
| Merged: weight average (mergekit linear)     | 0.8942 | 0.8436 | 0.8440  |
| Merged: task arithmetic                      | 0.9835 | 0.8740 | 0.9132  |
| Merged: TIES                                 | 0.9755 | 0.8946 | 0.9164  |
| Merged: DARE-TIES                            | 0.9795 | 0.8876 | 0.9153  |

Per class, recall:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 1.0000  |
| TF-IDF + logistic regression                 | 0.4997 | 0.4672 | 0.8774  |
| CodeBERT, no fine-tuning                     | 1.0000 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9914 | 0.9069 | 0.9960  |
| Ensemble: both specialists run separately    | 0.9763 | 0.7159 | 0.9872  |
| Merged: weight average (mergekit linear)     | 0.8187 | 0.6825 | 0.9277  |
| Merged: task arithmetic                      | 0.9433 | 0.7932 | 0.9571  |
| Merged: TIES                                 | 0.9466 | 0.7901 | 0.9652  |
| Merged: DARE-TIES                            | 0.9440 | 0.7926 | 0.9627  |

Per class, f1:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 0.7381  |
| TF-IDF + logistic regression                 | 0.5636 | 0.5443 | 0.8043  |
| CodeBERT, no fine-tuning                     | 0.3322 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9908 | 0.9458 | 0.9813  |
| Ensemble: both specialists run separately    | 0.9696 | 0.8214 | 0.9447  |
| Merged: weight average (mergekit linear)     | 0.8548 | 0.7545 | 0.8839  |
| Merged: task arithmetic                      | 0.9630 | 0.8316 | 0.9347  |
| Merged: TIES                                 | 0.9609 | 0.8391 | 0.9402  |
| Merged: DARE-TIES                            | 0.9614 | 0.8374 | 0.9384  |

Per class, auc:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                 | 0.8817 | 0.8249 | 0.8542  |
| CodeBERT, no fine-tuning                     | 0.5416 | 0.4337 | 0.5003  |
| Joint baseline (all training rows, 3 labels) | 0.9952 | 0.9966 | 0.9978  |
| Ensemble: both specialists run separately    | 0.9984 | 0.9641 | 0.9803  |
| Merged: weight average (mergekit linear)     | 0.9620 | 0.9177 | 0.9065  |
| Merged: task arithmetic                      | 0.9879 | 0.9429 | 0.9508  |
| Merged: TIES                                 | 0.9897 | 0.9415 | 0.9588  |
| Merged: DARE-TIES                            | 0.9886 | 0.9427 | 0.9559  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[1517, 0, 0], [1644, 0, 0], [4454, 0, 0]]`
- Joint baseline (all training rows, 3 labels): `[[1504, 0, 13], [15, 1491, 138], [0, 18, 4436]]`
- Ensemble: both specialists run separately: `[[1481, 2, 34], [43, 1177, 424], [14, 43, 4397]]`
- Merged: weight average (mergekit linear): `[[1242, 10, 265], [23, 1122, 499], [124, 198, 4132]]`
- Merged: task arithmetic: `[[1431, 8, 78], [13, 1304, 327], [11, 180, 4263]]`
- Merged: TIES: `[[1436, 8, 73], [26, 1299, 319], [10, 145, 4299]]`
- Merged: DARE-TIES: `[[1432, 8, 77], [21, 1303, 320], [9, 157, 4288]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 6.768   | 6.723   | 13.274      | 0.064           | 0.167               | 0.154               | 0.221                   | 0.376                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage    | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:---------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check    | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.033                    | 16.9         |
| spec_b   | 10.8      | 0.0128    | 0.0054    | 0.0097    | 0.0279      | 0                            | 0.073                    | 70.8         |
| joint    | 49.5      | 0.0588    | 0.0248    | 0.0445    | 0.1281      | 0                            | 0.028                    | 71.2         |
| spec_a   | 12.5      | 0.0148    | 0.0063    | 0.0113    | 0.0324      | 0                            | 0.04                     | 70.9         |
| merge    | 9.8       | 0.0102    | 0.0050    | 0.0089    | 0.0241      | 0                            | 0.05                     | 62.4         |
| evaluate | 6.9       | 0.0047    | 0.0047    | 0.0062    | 0.0156      | 0                            | 0.02                     | 41.2         |

