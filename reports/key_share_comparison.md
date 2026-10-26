# Key-share comparison

Runs: `runs/2026-10-25_14-31-52_k80` (key share 80%), `runs/2026-10-25_15-35-40_k50` (key share 50%). Same 7615 test rows in every run, and the joint model's test probabilities are identical in every run (both checked).

## 1. Did the skew make specialists? (test F1 per class)

| key share   | model          | F1 A   | F1 B   | F1 Other   |
|:------------|:---------------|:-------|:-------|:-----------|
| 80%         | Specialist A   | 0.9594 | 0.8760 | 0.9665     |
| 80%         | Specialist B   | 0.9702 | 0.9118 | 0.9655     |
| 80%         | Joint baseline | 0.9855 | 0.9376 | 0.9775     |
| 50%         | Specialist A   | 0.9709 | 0.9039 | 0.9704     |
| 50%         | Specialist B   | 0.9825 | 0.9276 | 0.9740     |
| 50%         | Joint baseline | 0.9855 | 0.9376 | 0.9775     |

## 2. Test macro-F1 [95% CI]

| model                               | 80% (`2026-10-25_14-31-52_k80`)   | 50% (`2026-10-25_15-35-40_k50`)   |
|:------------------------------------|:----------------------------------|:----------------------------------|
| Specialist A                        | 0.9340 [0.927, 0.940]             | 0.9484 [0.943, 0.954]             |
| Specialist B                        | 0.9491 [0.944, 0.954]             | 0.9614 [0.956, 0.966]             |
| Joint baseline                      | 0.9669 [0.962, 0.971]             | 0.9669 [0.962, 0.971]             |
| Ensemble                            | 0.9495 [0.944, 0.955]             | 0.9614 [0.956, 0.966]             |
| Merged: weight average              | 0.9388 [0.932, 0.945]             | 0.9577 [0.952, 0.962]             |
| Merged: task arithmetic             | 0.9505 [0.945, 0.956]             | 0.9701 [0.966, 0.974]             |
| Merged: TIES                        | 0.9527 [0.948, 0.958]             | 0.9700 [0.966, 0.974]             |
| Merged: DARE-TIES                   | 0.9521 [0.947, 0.957]             | 0.9677 [0.963, 0.972]             |
| Headline merge (best on validation) | 0.9527 [0.948, 0.958] (TIES)      | 0.9677 [0.963, 0.972] (DARE-TIES) |

## 3. Headline merge vs. joint model (ceiling) and ensemble (two models)

| key share   | headline merge    | Δ macro F1 vs joint [95% CI]   | Δ macro F1 vs ensemble [95% CI]   |
|:------------|:------------------|:-------------------------------|:----------------------------------|
| 80%         | Merged: TIES      | -0.0141 [-0.018, -0.010]       | +0.0033 [-0.001, +0.007]          |
| 50%         | Merged: DARE-TIES | +0.0008 [-0.003, +0.004]       | +0.0063 [+0.003, +0.010]          |

## 4. Paired Δ macro-F1 against key share 50% [95% CI]

Same test rows, same bootstrap resamples. A CI that excludes 0 means the key share changed the result.

| model                               | 80% (`2026-10-25_14-31-52_k80`) − 50% (`2026-10-25_15-35-40_k50`)   |
|:------------------------------------|:--------------------------------------------------------------------|
| Specialist A                        | -0.0144 [-0.019, -0.009]                                            |
| Specialist B                        | -0.0122 [-0.017, -0.007]                                            |
| Ensemble                            | -0.0119 [-0.016, -0.008]                                            |
| Merged: weight average              | -0.0189 [-0.024, -0.014]                                            |
| Merged: task arithmetic             | -0.0196 [-0.025, -0.015]                                            |
| Merged: TIES                        | -0.0172 [-0.022, -0.013]                                            |
| Merged: DARE-TIES                   | -0.0155 [-0.020, -0.011]                                            |
| Headline merge (best on validation) | -0.0149 [-0.019, -0.011]                                            |

