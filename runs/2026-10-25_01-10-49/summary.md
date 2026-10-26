# Pilot results: `runs/2026-10-25_01-10-49`

## Data and split

| split   | A    | B    | Other   | rows   |
|:--------|:-----|:-----|:--------|:-------|
| train   | 6448 | 5910 | 13787   | 26145  |
| val     | 652  | 655  | 1531    | 2838   |
| test    | 1517 | 1644 | 4454    | 7615   |

## Training (identical settings, only the loss weights differ)

Input `edit`, start `models/base` (shared 3-class head, frozen), AdamW (adamw_torch_fused), lr 2e-05, batch 32, weight decay 0.01, linear schedule with 10% warm-up, max 20 epochs, early stopping on validation macro-F1 (patience 5), max_len 256, bf16, seed 42. Emphasis factor 3.0.

| model                        | loss weights A / B / Other   | epochs run   | best epoch   | val macro-F1   | minutes   |
|:-----------------------------|:-----------------------------|:-------------|:-------------|:---------------|:----------|
| Specialist A (A weighted ×3) | 2.009 / 0.670 / 0.670        | 11           | 6            | 0.9815         | 13.2      |
| Specialist B (B weighted ×3) | 0.689 / 2.066 / 0.689        | 16           | 11           | 0.9851         | 19.6      |
| Joint baseline (unweighted)  | 1.000 / 1.000 / 1.000        | 10           | 5            | 0.9801         | 11.9      |

<details><summary>Specialist A (A weighted ×3): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.776        | 0.8254         |
| 2       | 0.2004       | 0.9614         |
| 3       | 0.0743       | 0.9764         |
| 4       | 0.0404       | 0.972          |
| 5       | 0.0254       | 0.9796         |
| 6       | 0.0186       | 0.9815         |
| 7       | 0.0153       | 0.981          |
| 8       | 0.0128       | 0.9784         |
| 9       | 0.0095       | 0.9754         |
| 10      | 0.0085       | 0.9797         |
| 11      | 0.0077       | 0.9757         |

</details>

<details><summary>Specialist B (B weighted ×3): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.8041       | 0.7724         |
| 2       | 0.2234       | 0.9641         |
| 3       | 0.0986       | 0.9762         |
| 4       | 0.0448       | 0.9783         |
| 5       | 0.0293       | 0.9746         |
| 6       | 0.0208       | 0.9737         |
| 7       | 0.0206       | 0.9793         |
| 8       | 0.0154       | 0.9736         |
| 9       | 0.0158       | 0.9807         |
| 10      | 0.014        | 0.9793         |
| 11      | 0.0087       | 0.9851         |
| 12      | 0.0092       | 0.9809         |
| 13      | 0.0069       | 0.9803         |
| 14      | 0.0074       | 0.9795         |
| 15      | 0.0054       | 0.981          |
| 16      | 0.0046       | 0.9824         |

</details>

<details><summary>Joint baseline (unweighted): per-epoch history</summary>

| epoch   | train_loss   | val_macro_f1   |
|:--------|:-------------|:---------------|
| 1       | 0.7696       | 0.842          |
| 2       | 0.1784       | 0.9631         |
| 3       | 0.0762       | 0.9764         |
| 4       | 0.041        | 0.9749         |
| 5       | 0.027        | 0.9801         |
| 6       | 0.0168       | 0.9762         |
| 7       | 0.0175       | 0.9795         |
| 8       | 0.0125       | 0.9773         |
| 9       | 0.0115       | 0.9748         |
| 10      | 0.0095       | 0.9767         |

</details>

## Merging (mergekit; settings chosen on validation macro-F1)

| method                                   | mergekit merge_method   | normalize   | chosen on validation    | val macro-F1   | settings tried   |
|:-----------------------------------------|:------------------------|:------------|:------------------------|:---------------|:-----------------|
| Merged: weight average (mergekit linear) | linear                  | –           | weights 0.5 / 0.5       | 0.9843         | 1                |
| Merged: task arithmetic                  | task_arithmetic         | False       | lambda 0.6              | 0.9887         | 10               |
| Merged: TIES                             | ties                    | True        | density 0.5, lambda 1.0 | 0.9898         | 36               |
| Merged: DARE-TIES                        | dare_ties               | True        | density 0.9, lambda 1.0 | 0.9884         | 30               |

Check, each method applied to Specialist A alone (λ 1, density 1) gives back Specialist A: ta: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 2.2e-02, bf16 inference), ties: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 2.2e-02, bf16 inference), dare_ties: max weight diff 9.3e-10, same predicted class on every row True (max prob diff 2.2e-02, bf16 inference)

Task arithmetic, validation macro-F1 by λ:

| λ            | 0.1    | 0.2    | 0.3    | 0.4    | 0.5    | 0.6    | 0.7    | 0.8    | 0.9    | 1.0    |
|:-------------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|:-------|
| val macro-F1 | 0.1360 | 0.6429 | 0.8502 | 0.9658 | 0.9843 | 0.9887 | 0.9849 | 0.9844 | 0.9832 | 0.9796 |

Merged: TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.2978 | 0.8988 | 0.9667 | 0.9817 | 0.9863 | 0.9829 |
| 0.2           | 0.8549 | 0.9694 | 0.9846 | 0.9892 | 0.9846 | 0.9746 |
| 0.3           | 0.8917 | 0.9789 | 0.9881 | 0.9858 | 0.9841 | 0.9529 |
| 0.5           | 0.9045 | 0.9828 | 0.9898 | 0.9858 | 0.9841 | 0.9359 |
| 0.7           | 0.8828 | 0.9820 | 0.9889 | 0.9855 | 0.9834 | 0.9399 |
| 1.0           | 0.8444 | 0.9759 | 0.9883 | 0.9852 | 0.9849 | 0.9680 |

Merged: DARE-TIES, validation macro-F1 (rows: density, columns: λ):

| density \ λ   | 0.5    | 0.75   | 1.0    | 1.25   | 1.5    | 2.0    |
|:--------------|:-------|:-------|:-------|:-------|:-------|:-------|
| 0.1           | 0.9784 | 0.9851 | 0.9758 | 0.8947 | 0.7114 | 0.2263 |
| 0.3           | 0.9749 | 0.9851 | 0.9820 | 0.9672 | 0.8994 | 0.5670 |
| 0.5           | 0.9632 | 0.9827 | 0.9854 | 0.9817 | 0.9521 | 0.7320 |
| 0.7           | 0.9294 | 0.9854 | 0.9856 | 0.9835 | 0.9782 | 0.8734 |
| 0.9           | 0.8775 | 0.9801 | 0.9884 | 0.9851 | 0.9834 | 0.9386 |

## Test results (7615 rows: A 1517, B 1644, Other 4454)

Macro = unweighted mean over A, B, Other. AUC = one-vs-rest from the softmax probabilities. CIs: paired percentile bootstrap, 1000 resamples of the test rows.

| model                                    | accuracy   | macro precision   | macro recall   | macro F1 [95% CI]     | macro AUC [95% CI]    | Δ macro F1 vs joint [95% CI]   |
|:-----------------------------------------|:-----------|:------------------|:---------------|:----------------------|:----------------------|:-------------------------------|
| Majority class                           | 0.5849     | 0.1950            | 0.3333         | 0.2460 [0.243, 0.249] | 0.5000 [0.500, 0.500] | –                              |
| TF-IDF + logistic regression             | 0.7136     | 0.6802            | 0.6147         | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | -0.3188 [-0.332, -0.306]       |
| CodeBERT, no fine-tuning                 | 0.1992     | 0.0664            | 0.3333         | 0.1107 [0.107, 0.115] | 0.4918 [0.482, 0.501] | -0.8454 [-0.852, -0.839]       |
| Specialist A (A weighted ×3)             | 0.9715     | 0.9689            | 0.9630         | 0.9657 [0.961, 0.970] | 0.9942 [0.993, 0.996] | +0.0096 [+0.005, +0.015]       |
| Specialist B (B weighted ×3)             | 0.9694     | 0.9745            | 0.9568         | 0.9648 [0.960, 0.969] | 0.9942 [0.993, 0.996] | +0.0086 [+0.005, +0.013]       |
| Joint baseline (unweighted)              | 0.9634     | 0.9704            | 0.9454         | 0.9561 [0.951, 0.961] | 0.9946 [0.993, 0.996] | –                              |
| Merged: weight average (mergekit linear) | 0.9645     | 0.9701            | 0.9492         | 0.9589 [0.954, 0.964] | 0.9965 [0.996, 0.997] | +0.0027 [-0.002, +0.007]       |
| Merged: task arithmetic                  | 0.9708     | 0.9758            | 0.9591         | 0.9669 [0.962, 0.971] | 0.9972 [0.996, 0.998] | +0.0108 [+0.007, +0.015]       |
| Merged: TIES                             | 0.9728     | 0.9776            | 0.9615         | 0.9691 [0.965, 0.973] | 0.9970 [0.996, 0.998] | +0.0129 [+0.009, +0.017]       |
| Merged: DARE-TIES                        | 0.9747     | 0.9787            | 0.9644         | 0.9711 [0.967, 0.975] | 0.9969 [0.996, 0.998] | +0.0150 [+0.011, +0.019]       |

Per class, precision:

| model                                    | A      | B      | Other   |
|:-----------------------------------------|:-------|:-------|:--------|
| Majority class                           | 0.0000 | 0.0000 | 0.5849  |
| TF-IDF + logistic regression             | 0.6462 | 0.6520 | 0.7424  |
| CodeBERT, no fine-tuning                 | 0.1992 | 0.0000 | 0.0000  |
| Specialist A (A weighted ×3)             | 0.9703 | 0.9609 | 0.9756  |
| Specialist B (B weighted ×3)             | 0.9843 | 0.9772 | 0.9619  |
| Joint baseline (unweighted)              | 0.9720 | 0.9853 | 0.9538  |
| Merged: weight average (mergekit linear) | 0.9806 | 0.9733 | 0.9565  |
| Merged: task arithmetic                  | 0.9893 | 0.9745 | 0.9636  |
| Merged: TIES                             | 0.9881 | 0.9791 | 0.9657  |
| Merged: DARE-TIES                        | 0.9881 | 0.9792 | 0.9687  |

Per class, recall:

| model                                    | A      | B      | Other   |
|:-----------------------------------------|:-------|:-------|:--------|
| Majority class                           | 0.0000 | 0.0000 | 1.0000  |
| TF-IDF + logistic regression             | 0.4997 | 0.4672 | 0.8774  |
| CodeBERT, no fine-tuning                 | 1.0000 | 0.0000 | 0.0000  |
| Specialist A (A weighted ×3)             | 0.9895 | 0.9124 | 0.9872  |
| Specialist B (B weighted ×3)             | 0.9934 | 0.8844 | 0.9926  |
| Joint baseline (unweighted)              | 0.9855 | 0.8546 | 0.9960  |
| Merged: weight average (mergekit linear) | 0.9684 | 0.8875 | 0.9917  |
| Merged: task arithmetic                  | 0.9796 | 0.9057 | 0.9919  |
| Merged: TIES                             | 0.9815 | 0.9100 | 0.9930  |
| Merged: DARE-TIES                        | 0.9815 | 0.9185 | 0.9930  |

Per class, f1:

| model                                    | A      | B      | Other   |
|:-----------------------------------------|:-------|:-------|:--------|
| Majority class                           | 0.0000 | 0.0000 | 0.7381  |
| TF-IDF + logistic regression             | 0.5636 | 0.5443 | 0.8043  |
| CodeBERT, no fine-tuning                 | 0.3322 | 0.0000 | 0.0000  |
| Specialist A (A weighted ×3)             | 0.9798 | 0.9360 | 0.9814  |
| Specialist B (B weighted ×3)             | 0.9888 | 0.9285 | 0.9770  |
| Joint baseline (unweighted)              | 0.9787 | 0.9153 | 0.9744  |
| Merged: weight average (mergekit linear) | 0.9745 | 0.9284 | 0.9738  |
| Merged: task arithmetic                  | 0.9844 | 0.9388 | 0.9775  |
| Merged: TIES                             | 0.9848 | 0.9433 | 0.9792  |
| Merged: DARE-TIES                        | 0.9848 | 0.9479 | 0.9807  |

Per class, auc:

| model                                    | A      | B      | Other   |
|:-----------------------------------------|:-------|:-------|:--------|
| Majority class                           | 0.5000 | 0.5000 | 0.5000  |
| TF-IDF + logistic regression             | 0.8817 | 0.8249 | 0.8542  |
| CodeBERT, no fine-tuning                 | 0.5417 | 0.4341 | 0.4996  |
| Specialist A (A weighted ×3)             | 0.9992 | 0.9863 | 0.9973  |
| Specialist B (B weighted ×3)             | 0.9988 | 0.9876 | 0.9961  |
| Joint baseline (unweighted)              | 0.9993 | 0.9893 | 0.9953  |
| Merged: weight average (mergekit linear) | 0.9977 | 0.9946 | 0.9971  |
| Merged: task arithmetic                  | 0.9983 | 0.9957 | 0.9975  |
| Merged: TIES                             | 0.9987 | 0.9941 | 0.9983  |
| Merged: DARE-TIES                        | 0.9984 | 0.9952 | 0.9971  |

Confusion matrices (rows = true A, B, Other; columns = predicted A, B, Other):

- CodeBERT, no fine-tuning: `[[1517, 0, 0], [1644, 0, 0], [4454, 0, 0]]`
- Specialist A (A weighted ×3): `[[1501, 8, 8], [42, 1500, 102], [4, 53, 4397]]`
- Specialist B (B weighted ×3): `[[1507, 1, 9], [24, 1454, 166], [0, 33, 4421]]`
- Joint baseline (unweighted): `[[1495, 3, 19], [43, 1405, 196], [0, 18, 4436]]`
- Merged: weight average (mergekit linear): `[[1469, 3, 45], [29, 1459, 156], [0, 37, 4417]]`
- Merged: task arithmetic: `[[1486, 3, 28], [16, 1489, 139], [0, 36, 4418]]`
- Merged: TIES: `[[1489, 1, 27], [18, 1496, 130], [0, 31, 4423]]`
- Merged: DARE-TIES: `[[1489, 1, 27], [18, 1510, 116], [0, 31, 4423]]`

## Task vectors (encoder only, τ = fine-tuned − base)

| ‖τ_A‖   | ‖τ_B‖   | ‖τ_joint‖   | cos(τ_A, τ_B)   | cos(τ_A, τ_joint)   | cos(τ_B, τ_joint)   | cos(τ_A+τ_B, τ_joint)   | opposite signs, A vs B   |
|:--------|:--------|:------------|:----------------|:--------------------|:--------------------|:------------------------|:-------------------------|
| 10.565  | 12.185  | 9.682       | 0.279           | 0.358               | 0.410               | 0.482                   | 0.329                    |

