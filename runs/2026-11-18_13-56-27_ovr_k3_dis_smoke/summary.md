# Results: `runs/2026-11-18_13-56-27_ovr_k3_dis_smoke` (one-vs-rest specialists, 1 'not mine' row per own row)

k = 3, **disjoint** setting (`reports/k3_settings_rationale.md`). Classes: A, B, C, Other. Taken from other runs: Specialist C from `runs/2026-11-18_13-51-32_ovr_k3_smoke`; Joint baseline from `runs/2026-11-18_13-51-32_ovr_k3_smoke`.

## Data and split

| split   | A    | B    | C    | Other   | rows   |
|:--------|:-----|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 3328 | 10459   | 26145  |
| val     | 652  | 655  | 323  | 1208    | 2838   |
| test    | 1517 | 1644 | 907  | 3547    | 7615   |

## Training (identical settings; the specialists differ in rows and loss)

Each specialist sees every training row of its own class ("mine") and 1× as many other rows ("not mine"; `common.ovr_rows`, seeded, stratified by bug type). Its loss is binary cross-entropy on its own head output only (A: output 0, B: output 1, C: output 2). The joint model learns all 4 labels on all rows. Input `edit`, start `models/base_k3` (shared 4-output head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping with patience 5, max_len 256, bf16, seed 42.

| model                                        | loss                  | training rows A / B / C / Other   | rows   | epochs run   | best epoch   | early stopping on             | taken from                            | best value   | minutes   |
|:---------------------------------------------|:----------------------|:----------------------------------|:-------|:-------------|:-------------|:------------------------------|:--------------------------------------|:-------------|:----------|
| Specialist A (is it A?)                      | binary CE on output 0 | 200 / 112 / 0 / 88                | 400    | 2            | 2            | val own-class AUC (no C rows) | –                                     | 0.6182       | 0.2       |
| Specialist B (is it B?)                      | binary CE on output 1 | 112 / 200 / 0 / 88                | 400    | 2            | 2            | val own-class AUC (no C rows) | –                                     | 0.6411       | 0.2       |
| Specialist C (is it C?)                      | binary CE on output 2 | 16 / 15 / 43 / 12                 | 86     | 2            | 2            | val own-class AUC             | runs/2026-11-18_13-51-32_ovr_k3_smoke | 0.5580       | 0.1       |
| Joint baseline (all training rows, 4 labels) | 3-class cross-entropy | 200 / 200 / 43 / 157              | 600    | 2            | 2            | val macro-F1                  | runs/2026-11-18_13-51-32_ovr_k3_smoke | 0.2577       | 0.2       |

<details><summary>Specialist A (is it A?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.711        | 0.5352        |
| 2       | 0.6907       | 0.6182        |

</details>

<details><summary>Specialist B (is it B?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.6932       | 0.6193        |
| 2       | 0.6878       | 0.6411        |

</details>

<details><summary>Specialist C (is it C?): per-epoch history</summary>

| epoch   | train_loss   | val_own_auc   |
|:--------|:-------------|:--------------|
| 1       | 0.7124       | 0.5322        |
| 2       | 0.6851       | 0.558         |

</details>

<details><summary>Joint baseline (all training rows, 4 labels): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 1.3444       | 0.2247         |
| 2       | 1.2573       | 0.2577         |

</details>

## Specialists on validation (checks G1 and G2)

G1: own-class AUC ≥ the joint model's one-vs-rest AUC for that class − 0.01. G2: claims (calibrated p ≥ 0.5) at most 10% of every other class's rows; a specialist that learned "everything is mine" claims 100%.

| specialist              | own-class AUC   | joint's AUC, same class   | G1   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   | G2   | Platt [coef, intercept]   | C rows seen (train / early-stopping val)   |
|:------------------------|:----------------|:--------------------------|:-----|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|:-----|:--------------------------|:-------------------------------------------|
| Specialist A (is it A?) | 0.6187          | 0.7012                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000           | 0.000               | pass | 0.716, -0.664             | 0 / 0                                      |
| Specialist B (is it B?) | 0.6393          | 0.6749                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000           | 0.000               | pass | 1.417, -0.639             | 0 / 0                                      |
| Specialist C (is it C?) | 0.5580          | 0.6348                    | FAIL | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000           | 0.000               | pass | 0.121, -2.374             | – (own class)                              |

## Merging (mergekit; settings chosen on validation macro-F1)

Each merge reads the own outputs (0 = A, 1 = B, 2 = C) in one forward pass. They are Platt-calibrated on validation and combined into p_A, p_B, p_C and p_Other = (1 − p_A)(1 − p_B)(1 − p_C) (`common.combine_ovr`); prediction = argmax.

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | val macro-F1 uncalibrated   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:----------------------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.0989         | 0.0399                      | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.5              | 0.0989         | 0.0399                      | 2                |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.0 | 0.0989         | 0.0399                      | 1                |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.5, lambda 1.0 | 0.0989         | 0.0399                      | 1                |

Headline merge (best validation macro-F1): **Merged: weight average (mergekit linear)**.

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 3.7e-04, bf16 inference), ties: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 3.7e-04, bf16 inference), dare_ties: max weight diff 1.5e-11, same mine / not-mine call on every row True (max logit diff 3.7e-04, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.5    | 1.0    |
|:-------------|:-------|:-------|
| val macro-F1 | 0.0989 | 0.0989 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.0989 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 1.0    |
|:--------------|:-------|
| 0.5           | 0.0989 |

## Test results (300 rows: A 100, B 100, C 17, Other 83)

Specialists alone, as detectors of their own class (calibrated p ≥ 0.5):

| specialist              | own-class AUC   | precision   | recall   | F1     | claims A rows   | claims B rows   | claims C rows   | claims Other rows   |
|:------------------------|:----------------|:------------|:---------|:-------|:----------------|:----------------|:----------------|:--------------------|
| Specialist A (is it A?) | 0.6144          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000           | 0.000               |
| Specialist B (is it B?) | 0.5817          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000           | 0.000               |
| Specialist C (is it C?) | 0.7779          | 0.0000      | 0.0000   | 0.0000 | 0.000           | 0.000           | 0.000           | 0.000               |

4-class models. Macro = unweighted mean over A, B, C, Other. AUC = one-vs-rest from the probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                               | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:----------------------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| CodeBERT, no fine-tuning                            | 0.1533     | 0.0937            | 0.3103         | 0.1115 [0.087, 0.136] | 0.5494 [0.501, 0.597] | -0.1260 [-0.168, -0.082]       |
| Joint baseline (all training rows, 4 labels)        | 0.4000     | 0.2039            | 0.3000         | 0.2375 [0.204, 0.267] | 0.6359 [0.586, 0.681] | –                              |
| Merged: weight average (mergekit linear) (headline) | 0.2767     | 0.0692            | 0.2500         | 0.1084 [0.092, 0.123] | 0.5725 [0.523, 0.616] | -0.1291 [-0.167, -0.089]       |
| Merged: task arithmetic                             | 0.2767     | 0.0692            | 0.2500         | 0.1084 [0.092, 0.123] | 0.5538 [0.501, 0.607] | -0.1291 [-0.167, -0.089]       |
| Merged: TIES                                        | 0.2767     | 0.0692            | 0.2500         | 0.1084 [0.092, 0.123] | 0.5479 [0.494, 0.600] | -0.1291 [-0.167, -0.089]       |
| Merged: DARE-TIES                                   | 0.2767     | 0.0692            | 0.2500         | 0.1084 [0.092, 0.123] | 0.5330 [0.478, 0.588] | -0.1291 [-0.167, -0.089]       |

What the calibration adds:

| model                                    | macro F1 uncalibrated (plain sigmoid)   | macro F1 calibrated   |
|:-----------------------------------------|:----------------------------------------|:----------------------|
| Merged: weight average (mergekit linear) | 0.0268                                  | 0.1084                |
| Merged: task arithmetic                  | 0.0268                                  | 0.1084                |
| Merged: TIES                             | 0.0268                                  | 0.1084                |
| Merged: DARE-TIES                        | 0.0268                                  | 0.1084                |

Per class, precision:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2941 | 0.0000 | 0.0808 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.4340 | 0.3814 | 0.0000 | 0.0000  |
| Merged: weight average (mergekit linear)     | 0.0000 | 0.0000 | 0.0000 | 0.2767  |
| Merged: task arithmetic                      | 0.0000 | 0.0000 | 0.0000 | 0.2767  |
| Merged: TIES                                 | 0.0000 | 0.0000 | 0.0000 | 0.2767  |
| Merged: DARE-TIES                            | 0.0000 | 0.0000 | 0.0000 | 0.2767  |

Per class, recall:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.3000 | 0.0000 | 0.9412 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.4600 | 0.7400 | 0.0000 | 0.0000  |
| Merged: weight average (mergekit linear)     | 0.0000 | 0.0000 | 0.0000 | 1.0000  |
| Merged: task arithmetic                      | 0.0000 | 0.0000 | 0.0000 | 1.0000  |
| Merged: TIES                                 | 0.0000 | 0.0000 | 0.0000 | 1.0000  |
| Merged: DARE-TIES                            | 0.0000 | 0.0000 | 0.0000 | 1.0000  |

Per class, f1:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.2970 | 0.0000 | 0.1488 | 0.0000  |
| Joint baseline (all training rows, 4 labels) | 0.4466 | 0.5034 | 0.0000 | 0.0000  |
| Merged: weight average (mergekit linear)     | 0.0000 | 0.0000 | 0.0000 | 0.4334  |
| Merged: task arithmetic                      | 0.0000 | 0.0000 | 0.0000 | 0.4334  |
| Merged: TIES                                 | 0.0000 | 0.0000 | 0.0000 | 0.4334  |
| Merged: DARE-TIES                            | 0.0000 | 0.0000 | 0.0000 | 0.4334  |

Per class, auc:

| model                                        | A      | B      | C      | Other   |
|:---------------------------------------------|:-------|:-------|:-------|:--------|
| CodeBERT, no fine-tuning                     | 0.5144 | 0.4875 | 0.6649 | 0.5310  |
| Joint baseline (all training rows, 4 labels) | 0.6505 | 0.5963 | 0.7067 | 0.5902  |
| Merged: weight average (mergekit linear)     | 0.6116 | 0.5852 | 0.6313 | 0.4619  |
| Merged: task arithmetic                      | 0.6028 | 0.5851 | 0.5517 | 0.4757  |
| Merged: TIES                                 | 0.6119 | 0.5892 | 0.4774 | 0.5132  |
| Merged: DARE-TIES                            | 0.5935 | 0.5802 | 0.4548 | 0.5035  |

Confusion matrices (rows = true A, B, C, Other; columns = predicted A, B, C, Other):

- CodeBERT, no fine-tuning: `[[30, 0, 70, 0], [41, 0, 59, 0], [1, 0, 16, 0], [30, 0, 53, 0]]`
- Joint baseline (all training rows, 4 labels): `[[46, 54, 0, 0], [26, 74, 0, 0], [8, 9, 0, 0], [26, 57, 0, 0]]`
- Merged: weight average (mergekit linear): `[[0, 0, 0, 100], [0, 0, 0, 100], [0, 0, 0, 17], [0, 0, 0, 83]]`
- Merged: task arithmetic: `[[0, 0, 0, 100], [0, 0, 0, 100], [0, 0, 0, 17], [0, 0, 0, 83]]`
- Merged: TIES: `[[0, 0, 0, 100], [0, 0, 0, 100], [0, 0, 0, 17], [0, 0, 0, 83]]`
- Merged: DARE-TIES: `[[0, 0, 0, 100], [0, 0, 0, 100], [0, 0, 0, 17], [0, 0, 0, 83]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_C‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_C)   | cos(τ_B, τ_C)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_C, τ_joint)   | cos(τ_A+τ_B+τ_C, τ_joint)   | opposite signs, A vs B   | opposite signs, A vs C   | opposite signs, B vs C   |
|:--------|:--------|:--------|:------------|:----------------|:----------------|:----------------|:--------------------|:--------------------|:--------------------|:----------------------------|:-------------------------|:-------------------------|:-------------------------|
| 0.715   | 0.680   | 0.304   | 1.125       | 0.030           | 0.005           | -0.009          | -0.049              | 0.089               | 0.255               | 0.098                       | 0.350                    | 0.354                    | 0.359                    |

## Energy (CodeCarbon, whole machine, IT energy only: PUE 1)

Host soarserver-5. GPU measured (NVML energy counter); CPU estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3); RAM estimated from the number of memory modules: 54.0 W. "check" is the 5-minute idle baseline (30 s in a smoke run). Foreign = processes of others (GPU) and CPU use outside this run (CPU cores); see check E1 in `src/energy_report.py`.

| stage        | minutes   | GPU kWh   | CPU kWh   | RAM kWh   | total kWh   | most foreign GPU processes   | most foreign CPU cores   | mean GPU W   |
|:-------------|:----------|:----------|:----------|:----------|:------------|:-----------------------------|:-------------------------|:-------------|
| check        | 0.5       | 0.0001    | 0.0003    | 0.0005    | 0.0008      | 0                            | 0.044                    | 17.3         |
| adopt_spec_c | 0.0       | 0.0000    | 0.0000    | 0.0000    | 0.0001      | 0                            | 0.037                    | 32.1         |
| adopt_joint  | 0.0       | 0.0000    | 0.0000    | 0.0000    | 0.0001      | 0                            | 0.084                    | 33.5         |
| spec_a       | 0.2       | 0.0002    | 0.0001    | 0.0002    | 0.0004      | 0                            | 0.018                    | 49.3         |
| spec_b       | 0.2       | 0.0001    | 0.0001    | 0.0002    | 0.0004      | 0                            | 0.062                    | 52.3         |
| merge        | 0.6       | 0.0004    | 0.0003    | 0.0006    | 0.0013      | 0                            | 0.196                    | 36.9         |
| evaluate     | 1.7       | 0.0009    | 0.0008    | 0.0015    | 0.0033      | 0                            | 0.021                    | 31.3         |

