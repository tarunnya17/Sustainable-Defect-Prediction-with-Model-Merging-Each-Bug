# Results: `runs/2026-11-05_04-24-19_ovr` (one-vs-rest specialists, 1 'not mine' row per own row)

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1). The joint model learns all 3 labels on all rows. Input `edit`, start `models/base` (shared 3-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 42.

| model                                        | loss                  | training rows A / B / Other   | rows   | epochs run   | best epoch   | early stopping on   | best value   | minutes   |
|:---------------------------------------------|:----------------------|:------------------------------|:-------|:-------------|:-------------|:--------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 6,448 / 1,935 / 4,513         | 12,896 | 10           | 5            | val own-class AUC   | 0.9993       | 12.6      |
| Specialist B (is it B?)                      | binary CE on output 1 | 1,883 / 5,910 / 4,027         | 11,820 | 11           | 6            | val own-class AUC   | 0.9924       | 13.4      |
| Joint baseline (all training rows, 3 labels) | 3-class cross-entropy | 6,448 / 5,910 / 13,787        | 26,145 | 14           | 9            | val macro-F1        | 0.9879       | 34.7      |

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

<details><summary>Joint baseline (all training rows, 3 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.7551       | 0.8587         |
| 2       | 0.176        | 0.9606         |
| 3       | 0.0789       | 0.9743         |
| 4       | 0.0411       | 0.9815         |
| 5       | 0.0251       | 0.9797         |
| 6       | 0.0208       | 0.9802         |
| 7       | 0.016        | 0.9829         |
| 8       | 0.0128       | 0.9774         |
| 9       | 0.0131       | 0.9879         |
| 10      | 0.0096       | 0.9803         |
| 11      | 0.0077       | 0.9854         |
| 12      | 0.0062       | 0.9838         |
| 13      | 0.0072       | 0.9817         |
| 14      | 0.0077       | 0.9766         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   | G2   | Platt [coef, intercept]   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:--------------------|:-----|:--------------------------|
| Specialist A (is it A?) | 0.9993          | 0.9995                    | pass | 0.9804      | 0.9954   | 0.9878 | 0.995           | 0.020           | 0.000               | pass | 1.115, -1.734             |
| Specialist B (is it B?) | 0.9924          | 0.9974                    | pass | 0.9353      | 0.9496   | 0.9424 | 0.005           | 0.950           | 0.026               | pass | 0.704, -0.793             |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads outputs 0 (A) and 1 (B) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B and p_Other = (1 − p_A)(1 − p_B) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation     | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:-------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5        | 0.8883         | 0.8664                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 1.0               | 0.9293         | 0.9506                      | 10               |
| Merged: TIES                             | ties                    | True        | density 0.7, lambda 1.25 | 0.9440         | 0.9465                      | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.9, lambda 1.5  | 0.9413         | 0.9508                      | 30               |

Headline merge (best validation macro-F1): **Merged: TIES**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 9.4e-02, bf16 inference), ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 9.4e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same mine / not-mine call on every row True (max logit diff 9.4e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.2347 | 0.4940 | 0.7231 | 0.8359 | 0.8879 | 0.9112 | 0.9258 | 0.9268 | 0.9281 | 0.9293 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.4947 | 0.7538 | 0.8559 | 0.9075 | 0.9335 | 0.9409 |
| 0.2           | 0.6982 | 0.8580 | 0.9225 | 0.9383 | 0.9433 | 0.9397 |
| 0.3           | 0.7462 | 0.8879 | 0.9316 | 0.9384 | 0.9423 | 0.9343 |
| 0.5           | 0.7816 | 0.9004 | 0.9333 | 0.9409 | 0.9411 | 0.9319 |
| 0.7           | 0.7764 | 0.8939 | 0.9307 | 0.9440 | 0.9426 | 0.9344 |
| 1.0           | 0.7231 | 0.8771 | 0.9214 | 0.9407 | 0.9416 | 0.9406 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.8797 | 0.9240 | 0.9271 | 0.9196 | 0.8899 | 0.7055 |
| 0.3           | 0.8660 | 0.9218 | 0.9296 | 0.9316 | 0.9248 | 0.8308 |
| 0.5           | 0.8387 | 0.9199 | 0.9331 | 0.9333 | 0.9343 | 0.8778 |
| 0.7           | 0.8003 | 0.9054 | 0.9306 | 0.9343 | 0.9364 | 0.9180 |
| 0.9           | 0.7590 | 0.8877 | 0.9271 | 0.9409 | 0.9413 | 0.9370 |

## Test results (7615 rows: A 1517, B 1644, Other 4454)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.9970          | 0.9524      | 0.9769   | 0.9645 | 0.977           | 0.042           | 0.001               |
| Specialist B (is it B?) | 0.9622          | 0.8905      | 0.8060   | 0.8461 | 0.015           | 0.806           | 0.031               |

3-class models. Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                        | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:---------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|:----------------------------------|
| Majority class                               | 0.5849     | 0.1950            | 0.3333         | 0.2460 [0.243, 0.249] | 0.5000 [0.500, 0.500] | –                              | –                                 |
| TF-IDF + logistic regression                 | 0.7136     | 0.6802            | 0.6147         | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | -0.3264 [-0.340, -0.314]       | –                                 |
| CodeBERT, no fine-tuning                     | 0.1992     | 0.0664            | 0.3333         | 0.1107 [0.107, 0.115] | 0.4918 [0.482, 0.501] | -0.8531 [-0.859, -0.847]       | –                                 |
| Joint baseline (all training rows, 3 labels) | 0.9677     | 0.9750            | 0.9544         | 0.9638 [0.959, 0.968] | 0.9951 [0.994, 0.997] | –                              | –                                 |
| Ensemble: both specialists run separately    | 0.9324     | 0.9310            | 0.9134         | 0.9209 [0.914, 0.927] | 0.9806 [0.978, 0.983] | -0.0429 [-0.049, -0.037]       | –                                 |
| Merged: weight average (mergekit linear)     | 0.8619     | 0.8983            | 0.7904         | 0.8274 [0.818, 0.836] | 0.9356 [0.931, 0.940] | -0.1364 [-0.145, -0.128]       | -0.0935 [-0.103, -0.085]          |
| Merged: task arithmetic                      | 0.9018     | 0.9297            | 0.8541         | 0.8812 [0.873, 0.889] | 0.9524 [0.948, 0.957] | -0.0827 [-0.090, -0.076]       | -0.0398 [-0.047, -0.033]          |
| Merged: TIES (headline)                      | 0.9094     | 0.9343            | 0.8648         | 0.8920 [0.884, 0.900] | 0.9508 [0.946, 0.955] | -0.0718 [-0.079, -0.065]       | -0.0289 [-0.035, -0.023]          |
| Merged: DARE-TIES                            | 0.9095     | 0.9315            | 0.8668         | 0.8922 [0.884, 0.900] | 0.9537 [0.949, 0.958] | -0.0716 [-0.079, -0.065]       | -0.0287 [-0.035, -0.022]          |

**G3** (headline merge at most 0.02 macro-F1 below the ensemble): Δ -0.0289 → **FAIL**.

What the calibration adds:

| model                                     | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:------------------------------------------|:----------------------------------------|:----------------------|
| Ensemble: both specialists run separately | 0.9220                                  | 0.9209                |
| Merged: weight average (mergekit linear)  | 0.8058                                  | 0.8274                |
| Merged: task arithmetic                   | 0.9026                                  | 0.8812                |
| Merged: TIES                              | 0.8941                                  | 0.8920                |
| Merged: DARE-TIES                         | 0.9067                                  | 0.8922                |

Per class, precision:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 0.5849  |
| TF-IDF + logistic regression                 | 0.6462 | 0.6520 | 0.7424  |
| CodeBERT, no fine-tuning                     | 0.1992 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9908 | 0.9771 | 0.9571  |
| Ensemble: both specialists run separately    | 0.9562 | 0.9032 | 0.9335  |
| Merged: weight average (mergekit linear)     | 0.9340 | 0.9303 | 0.8306  |
| Merged: task arithmetic                      | 0.9724 | 0.9448 | 0.8719  |
| Merged: TIES                                 | 0.9716 | 0.9491 | 0.8821  |
| Merged: DARE-TIES                            | 0.9686 | 0.9413 | 0.8846  |

Per class, recall:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 1.0000  |
| TF-IDF + logistic regression                 | 0.4997 | 0.4672 | 0.8774  |
| CodeBERT, no fine-tuning                     | 1.0000 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9888 | 0.8826 | 0.9919  |
| Ensemble: both specialists run separately    | 0.9776 | 0.7950 | 0.9677  |
| Merged: weight average (mergekit linear)     | 0.8022 | 0.5845 | 0.9845  |
| Merged: task arithmetic                      | 0.9301 | 0.6454 | 0.9868  |
| Merged: TIES                                 | 0.9031 | 0.7038 | 0.9874  |
| Merged: DARE-TIES                            | 0.9136 | 0.7019 | 0.9847  |

Per class, f1:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.0000 | 0.0000 | 0.7381  |
| TF-IDF + logistic regression                 | 0.5636 | 0.5443 | 0.8043  |
| CodeBERT, no fine-tuning                     | 0.3322 | 0.0000 | 0.0000  |
| Joint baseline (all training rows, 3 labels) | 0.9898 | 0.9275 | 0.9742  |
| Ensemble: both specialists run separately    | 0.9668 | 0.8457 | 0.9503  |
| Merged: weight average (mergekit linear)     | 0.8631 | 0.7180 | 0.9011  |
| Merged: task arithmetic                      | 0.9508 | 0.7669 | 0.9258  |
| Merged: TIES                                 | 0.9361 | 0.8082 | 0.9318  |
| Merged: DARE-TIES                            | 0.9403 | 0.8042 | 0.9320  |

Per class, auc:

| model                                        | A      | B      | Other   |
|:---------------------------------------------|:-------|:-------|:--------|
| Majority class                               | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression                 | 0.8817 | 0.8249 | 0.8542  |
| CodeBERT, no fine-tuning                     | 0.5416 | 0.4337 | 0.5003  |
| Joint baseline (all training rows, 3 labels) | 0.9984 | 0.9914 | 0.9955  |
| Ensemble: both specialists run separately    | 0.9974 | 0.9600 | 0.9844  |
| Merged: weight average (mergekit linear)     | 0.9690 | 0.8880 | 0.9498  |
| Merged: task arithmetic                      | 0.9916 | 0.9001 | 0.9654  |
| Merged: TIES                                 | 0.9857 | 0.9130 | 0.9536  |
| Merged: DARE-TIES                            | 0.9895 | 0.9143 | 0.9572  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[1517, 0, 0], [1644, 0, 0], [4454, 0, 0]]`
- Joint baseline (all training rows, 3 labels): `[[1500, 0, 17], [12, 1451, 181], [2, 34, 4418]]`
- Ensemble: both specialists run separately: `[[1483, 0, 34], [64, 1307, 273], [4, 140, 4310]]`
- Merged: weight average (mergekit linear): `[[1217, 8, 292], [81, 961, 602], [5, 64, 4385]]`
- Merged: task arithmetic: `[[1411, 6, 100], [37, 1061, 546], [3, 56, 4395]]`
- Merged: TIES: `[[1370, 7, 140], [39, 1157, 448], [1, 55, 4398]]`
- Merged: DARE-TIES: `[[1386, 5, 126], [44, 1154, 446], [1, 67, 4386]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 6.695   | 7.792   | 11.602      | 0.074           | 0.184               | 0.174               | 0.243                   | 0.373                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage    | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:---------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check    | 5.0       | 0.0014    | 0.0025    | 0.0045    | 0.0084      | 0                            | 0.038                    | 16.3         |
| spec_a   | 12.5      | 0.0148    | 0.0063    | 0.0113    | 0.0324      | 0                            | 0.06                     | 70.9         |
| spec_b   | 13.3      | 0.0158    | 0.0067    | 0.0120    | 0.0344      | 0                            | 0.054                    | 70.9         |
| joint    | 34.6      | 0.0411    | 0.0173    | 0.0312    | 0.0896      | 0                            | 0.03                     | 71.2         |
| merge    | 9.8       | 0.0102    | 0.0050    | 0.0089    | 0.0241      | 0                            | 0.044                    | 62.4         |
| evaluate | 7.0       | 0.0048    | 0.0048    | 0.0063    | 0.0158      | 0                            | 0.024                    | 41.1         |

