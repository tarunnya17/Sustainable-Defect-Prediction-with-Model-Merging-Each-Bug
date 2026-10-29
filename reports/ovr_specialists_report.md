# One-vs-rest bug-type specialists, merged into one classifier (ManySStuBs4J + CodeBERT)

Branch `method/per-class-specialist`. Run folder **`runs/2026-10-28_14-01-30_ovr/`** (2026-10-28, one A100 shared with another user's job, 81 min).

All tables of the run are in `runs/2026-10-28_14-01-30_ovr/summary.md` (`src/report.py`). Per-row test probabilities are in `results/test_probs.parquet`.

## Short answer

- **Each specialist learned its own bug type without claiming everything else.** Both pass the two specialist checks fixed before the run:
  - G1: own-class validation AUC is within 0.01 of the joint model's (A 0.999, B 0.991).
  - G2: each claims at most 4.6% of other types' validation rows. The sibling project's step 9, with no "not mine" rows, had 100%.
- **The headline merge, TIES (chosen on validation), scores 0.909 test macro-F1:**
  - 0.058 below the joint model (0.967): Δ −0.058 [−0.065, −0.051];
  - 0.020 below running both specialists separately (ensemble 0.930): Δ −0.020 [−0.028, −0.014].
  - **G3** (merge at most 0.02 below the ensemble) **fails, just barely** (−0.0203).
  - DARE-TIES did a little better on test (0.916, −0.014 vs the ensemble), but it scored lower on validation, so it is not the headline.
- **Where the merge loses:** it leaves more A and B rows unclaimed, so they are predicted Other. TIES does this to 291 B rows and 92 A rows; the ensemble to 162 and 23.
- **Calibration is essential for the merge.** Re-fitting each output's scale on validation adds 0.03–0.15 macro-F1 to every merge. It adds nothing to the ensemble.
- **The ensemble itself is 0.037 below the joint model.** Specialist B is the weak part: test F1 0.863 on its own class, and it claims 4.9% of Other rows.
- **Compared with the label-skew design on `main`** (same test rows, identical joint model): this headline merge is 0.043 [0.037, 0.051] below the 80% label-skew merge, and 0.018 below even the 95% one. One-vs-rest specialists carry less information (no 3-class labels) and are harder to merge.
- **Read with care:** one seed, one split. TIES's chosen λ (2.0) is at the edge of its grid. The CIs cover only test-set sampling.

## 1. Why this design

The question: can specialists that **each only recognise their own bug type** be weight-merged into one model that classifies the defect?

Literature check (2026-10-28):
- A specialist trained only on its own class learns **"everything is mine"**, and merges of such models fail:
  - the sibling project's step 9: merged 0.43 vs joint 0.97; every specialist claimed 100% of all rows;
  - FedAwS (Yu et al., ICML 2020): one class per client gives "trivial or very poor classifiers";
  - FedOV (Diao et al., ICLR 2023): local models put unseen classes into their own;
  - CWE-specific detectors (arXiv 2408.02329): specialists flag other CWEs as their own.
- **The fix used there:** give each specialist **"not mine" examples**, FedOV's "unknown" class. Keep the class heads fixed and comparable (MagMax: frozen CLIP head; FedAwS: spread-out class embeddings).
- **Merging vs ensembles:** with the task unknown at test time, merging usually falls short of an ensemble, and routing does best (arXiv 2603.03535). So the ensemble is the bound to compare against.

## 2. Design

**Training rows** (`common.ovr_rows`). Each specialist gets every training row of its own type ("mine") and the same number of other rows ("not mine"). The other rows are drawn with sklearn `train_test_split`, stratified by bug type, seed 42. Their real types are never used in training.

| Training rows | Specialist A | Specialist B | Joint |
|---|---:|---:|---:|
| A (`DIFFERENT_METHOD_SAME_ARGS`) | 6,448 (mine) | 1,883 (not mine) | 6,448 |
| B (`CHANGE_IDENTIFIER`) | 1,935 (not mine) | 5,910 (mine) | 5,910 |
| Other (11 types) | 4,513 (not mine) | 4,027 (not mine) | 13,787 |
| **Total** | **12,896** | **11,820** | **26,145** |

**Model and loss:**
- Every model starts from `models/base/` (CodeBERT + marker tokens) and shares its **frozen** 3-output head. Only the encoder trains.
- Specialist A trains only output 0, with binary cross-entropy ("is it A?"); Specialist B only output 1. Output 2 (Other) is trained only by the joint model.
- Specialists stop early on own-class validation AUC; the joint model on validation macro-F1 (patience 5, at most 20 epochs). Otherwise the settings are those of the label-skew runs.

**From two "is it mine?" scores to one answer** (`common.combine_ovr`):
1. Platt-calibrate output 0 and output 1 on validation (sklearn `LogisticRegression` on one logit).
2. p_Other = (1 − p_A)(1 − p_B): neither specialist claims the row.
3. Normalise and take the argmax.

The merged model gets both outputs in **one forward pass**. The ensemble runs both specialists separately and applies the same rule.

**Merging:** mergekit with the same four methods and grids as before. Each grid point is calibrated and scored on validation.
- **Headline merge** = the best validation macro-F1.
- Check: merging Specialist A alone gives it back. Weights differ by at most 9.3e-10, and every validation row gets the same mine / not-mine call.

## 3. Training

| Model | Rows | Epochs run | Best epoch | Early stopping on | Best value | Minutes |
|---|---:|---:|---:|---|---:|---:|
| Specialist A | 12,896 | 14 | 9 | val own-class AUC | 0.9990 | 9.8 |
| Specialist B | 11,820 | 12 | 7 | val own-class AUC | 0.9912 | 9.2 |
| Joint | 26,145 | 20 | 19 | val macro-F1 | 0.9890 | 36.2 |

- The joint model ran on a shared GPU, so it took longer than in the label-skew runs (22–24 min).
- It is **bit-identical** to the joint model of all three label-skew runs: identical test probabilities, checked.

## 4. The specialists (checks G1 and G2)

Validation (the checks):

| Specialist | Own-class AUC | Joint's AUC, same class | G1 | Precision | Recall | F1 | Claims A rows | Claims B rows | Claims Other rows | G2 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| A | 0.9990 | 0.9999 | pass | 0.975 | 0.997 | 0.986 | – | 0.021 | 0.002 | pass |
| B | 0.9912 | 0.9967 | pass | 0.870 | 0.960 | 0.913 | 0.037 | – | 0.046 | pass |

Test (calibrated p ≥ 0.5):

| Specialist | Own-class AUC | Precision | Recall | F1 | Claims A rows | Claims B rows | Claims Other rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.9974 | 0.956 | 0.984 | 0.970 | – | 0.040 | 0.001 |
| B | 0.9691 | 0.852 | 0.875 | 0.863 | 0.020 | – | 0.049 |

- **The "not mine" rows did their job.** No specialist claims more than 5% of another type's rows. Without them, the sibling's specialists claimed 100%.
- **Specialist B is clearly weaker than Specialist A,** with lower AUC and precision. `CHANGE_IDENTIFIER` is harder to separate from the 11 Other types than `DIFFERENT_METHOD_SAME_ARGS` is. Specialist B also saw only 4,027 of the 13,787 Other rows as negatives.

## 5. Merge vs. ensemble vs. joint model (test, 7,615 rows)

CIs: paired percentile bootstrap, 1,000 resamples. ★ = headline merge (best on validation).

| Model | Accuracy | Macro-F1 [95% CI] | Macro-AUC | Δ F1 vs joint [95% CI] | Δ F1 vs ensemble [95% CI] |
|---|---:|---|---:|---|---|
| TF-IDF + logistic regression | 0.714 | 0.637 [0.625, 0.650] | 0.854 | −0.330 | – |
| **Joint** (all rows, 3 labels) | 0.971 | **0.967** [0.962, 0.971] | 0.992 | – | – |
| **Ensemble** (both specialists, two models) | 0.938 | **0.930** [0.923, 0.935] | 0.984 | −0.037 [−0.043, −0.031] | – |
| Merged: weight average | 0.849 | 0.814 [0.803, 0.824] | 0.917 | −0.153 [−0.163, −0.144] | −0.116 [−0.127, −0.106] |
| Merged: task arithmetic (λ 0.9) | 0.919 | 0.908 [0.901, 0.915] | 0.957 | −0.059 [−0.065, −0.053] | −0.022 [−0.029, −0.015] |
| **Merged: TIES** ★ (density 0.2, λ 2.0) | 0.922 | **0.909** [0.902, 0.916] | 0.971 | −0.058 [−0.065, −0.051] | −0.020 [−0.028, −0.014] |
| Merged: DARE-TIES (density 0.5, λ 1.25) | 0.925 | 0.916 [0.909, 0.922] | 0.965 | −0.051 [−0.057, −0.045] | −0.014 [−0.021, −0.007] |

- **G3: FAIL**, Δ −0.0203 against a threshold of −0.02. The CI [−0.028, −0.014] contains the threshold, so this is a borderline result, not a clear failure.
- **Ranking of the merges:** DARE-TIES ≈ TIES ≈ task arithmetic, far ahead of the plain average. **Plain averaging halves each specialist's change**, and with two near-unrelated task vectors that loses most of each skill.

**Where the errors are.** Test confusion counts:

| Error | Joint | Ensemble | Weight avg. | TA | TIES ★ | DARE-TIES |
|---|---:|---:|---:|---:|---:|---:|
| A row → Other | 25 | 23 | 424 | 148 | 92 | 132 |
| B row → Other | 153 | 162 | 507 | 359 | 291 | 323 |
| Other row → B | 25 | 219 | 107 | 89 | 120 | 97 |

- **The merges mostly fail by not claiming:** A and B rows fall through to Other.
- **The ensemble mostly fails by over-claiming:** Specialist B takes 219 Other rows.
- **Merging also blurs each specialist's ranking.** One-vs-rest AUC for A: ensemble 0.998, TIES 0.987. For B: ensemble 0.970, TIES 0.951. So part of the loss is interference between the two task vectors, not only a wrong threshold.

## 6. What the calibration does

Test macro-F1 without calibration (plain sigmoid) and with Platt scaling fitted on validation:

| Model | Uncalibrated | Calibrated |
|---|---:|---:|
| Ensemble | 0.931 | 0.930 |
| Merged: weight average | 0.659 | 0.814 |
| Merged: task arithmetic | 0.876 | 0.908 |
| Merged: TIES | 0.864 | 0.909 |
| Merged: DARE-TIES | 0.879 | 0.916 |

- A specialist's own scores need almost no correction, so calibration doesn't change the ensemble.
- **Merging shifts and shrinks the output scores,** so a merged model needs re-calibrating. That takes 4 numbers fitted on labelled validation rows.
- So **this design assumes a small labelled validation set covering all classes.** The merge settings (λ, density) are chosen on it as well.

## 7. Merge settings

- **Task arithmetic peaks at λ 0.9–1.0** (validation 0.950 and 0.950), i.e. close to adding both task vectors in full. The label-skew runs chose λ 0.9 (50%), 0.7 (80%) and 0.8 (95%).
- **The task vectors are almost unrelated: cos(τ_A, τ_B) = 0.07.** In the label-skew runs it was 0.40 / 0.21 / 0.13 at 50 / 80 / 95%. With unrelated vectors there is little redundancy, so each specialist's change is needed at full strength.
- **TIES chose λ 2.0, the largest value in its grid.** With `normalize: true`, TIES averages the entries the two vectors share, so λ ≈ 2 means "add both" again. At density 0.1 the validation score was still rising at λ 2.0 (0.951). A wider λ grid, chosen on validation, might help a little.
- **DARE-TIES peaks inside its grid** (λ 1.25–1.5).

## 8. Compared with the label-skew design (`main`)

Same test rows, same joint model (bit-identical). Paired Δ macro-F1 with 95% CI:

| | vs label-skew 50% | vs label-skew 80% | vs label-skew 95% |
|---|---|---|---|
| This headline merge (TIES) − that run's headline merge | −0.058 [−0.065, −0.052] | −0.043 [−0.051, −0.037] | −0.018 [−0.025, −0.012] |
| This ensemble − that run's ensemble | −0.032 [−0.037, −0.026] | −0.020 [−0.026, −0.013] | −0.011 [−0.017, −0.004] |

- In the label-skew design, every specialist learns all 3 labels (just with skewed rows). Here each knows only its own type, so **both the ensemble and the merge are weaker**.
- The merge's extra cost over the ensemble is similar to the most skewed label-skew run (−0.020 here, −0.013 at 95%).

## 9. What this does and doesn't show

**What it shows:**
1. **One-vs-rest specialists with "not mine" rows don't collapse.** They learn their type and leave other types alone (G1, G2 pass).
2. **They can be weight-merged into one working 3-class model:** 0.909–0.916, against 0.43 in the sibling's positives-only setup. But it is clearly below the joint model (−0.05 to −0.06) and slightly below the ensemble (−0.014 to −0.022).
3. **The merged model needs calibrating on labelled validation data**; without it, merges lose another 0.03–0.15.

**Limits:**
1. **One seed, one split, k = 2.** With 13 specialists there would be far more task vectors to interfere.
2. **The "not mine" rows are clean negatives:** they are known not to be the specialist's type. In practice a team's pool of other bug fixes might contain some of its own type (the positive-unlabeled setting); that's not tested.
3. **Negatives overlap between specialists.** For example, 1,935 B rows were "not mine" examples for A.
4. **TIES's chosen λ is at the edge of its grid** (§7).
5. **The joint model ran on a shared GPU.** That changed only its speed; the results are bit-identical.

## 10. Possible next steps

1. **More "not mine" rows for Specialist B** (`NEG_RATIO=2`): its weak precision (0.85) is the main reason the ensemble trails the joint model.
2. **A wider TIES λ grid** (2.5, 3), still chosen on validation.
3. **A third specialist (k = 3)**, to see how the merge's loss grows with more task vectors.
4. **The positive-unlabeled variant:** the "not mine" pool may contain the specialist's own type.
5. **3 seeds,** to measure the run-to-run spread.

## Reproduce

```
bash src/run_pilot.sh            # ~70 min on a free A100 (81 min on a shared one)
```

The training rows, models, merges and test predictions are deterministic.
