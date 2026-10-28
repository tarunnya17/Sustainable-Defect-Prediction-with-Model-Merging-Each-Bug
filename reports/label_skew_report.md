# Label-skewed specialists: merging vs. a joint model (ManySStuBs4J + CodeBERT)

Runs (one A100 each, run one after another):

| Key share | Run folder | Role | Date | Time |
|---|---|---|---|---:|
| 50% | `runs/2026-10-25_15-35-40_k50/` | control (random halves, no specialisation) | 2026-10-25 | 73 min |
| 80% | `runs/2026-10-25_14-31-52_k80/` | main (the RegMean setting) | 2026-10-25 | 64 min |
| 95% | `runs/2026-10-26_10-11-03_k95/` | strong skew | 2026-10-26 | 65 min |

Every table of a run is in `<run>/summary.md` (`src/report.py`), including precision and recall per class and every merge setting tried. The three runs are compared in `reports/key_share_comparison.md` (`src/compare_runs.py`).

## Short answer

**The more skewed the specialists' training data, the further the merged model falls behind.**

| Key share | Headline merge (test macro-F1) | Δ vs joint (0.967) | Δ vs ensemble | Δ vs the better specialist |
|---:|---|---|---|---|
| 50% | DARE-TIES 0.968 | +0.001 [−0.003, +0.004] | +0.006 [+0.003, +0.010] | +0.006 [+0.003, +0.010] |
| 80% | TIES 0.953 | −0.014 [−0.018, −0.010] | +0.003 [−0.001, +0.007] | +0.004 [−0.001, +0.008] |
| 95% | TIES 0.927 | **−0.040** [−0.046, −0.034] | **−0.013** [−0.019, −0.007] | **−0.006** [−0.012, −0.000] |

- **No skew (50%): the merge matches the joint model.** Two models, each trained on half the rows, merge into one that is as good as a model trained on all of them.
- **80% skew: the merge is as good as running both specialists side by side, and better than either alone, but 0.014 below the joint model.** The gap comes from the specialists, not from merging.
- **95% skew: the merge is worse than running both specialists.** It is also slightly worse than the better specialist alone; that interval only just excludes 0. The plain weight average almost collapses to the weaker specialist's level: 0.884, against 0.879 for Specialist A.
- **Most of the loss is on class B (`CHANGE_IDENTIFIER`).** B is the hardest class for every model.
  - The specialist that sees few B rows, Specialist A, sends many of them to Other: 503 of 1,644 at 95%.
  - The merge inherits part of this: 268 B rows go to Other, against 153 for the joint model.
- **The two specialists' encoder changes point in more different directions as the skew grows:** cos(τ_A, τ_B) is 0.40 at 50%, 0.21 at 80% and 0.13 at 95%.
- **Read with care.**
  - One seed and one split per share. The CIs cover only test-set sampling.
  - Two specialists trained on halves with the *same* class mix (the 50% run) still differ by 0.013 macro-F1, so single-model differences of that size may be run-to-run variation.
  - The 95% gaps are well beyond that. The 80% gap to the joint model (−0.014) is about the same size and needs more seeds to confirm.

## 1. Design

**Why the design changed.**
- In the pilot (`reports/pilot_report.md`), both specialists trained on the same rows and differed only in their loss weights. The merge therefore acted like a "model soup".
- The current design is the standard **label-skewed split** of two papers:
  - **RegMean** (Jin et al., ICLR 2023; RoBERTa-base on GLUE): 80% of a "key class" goes into one partition, everything else is split evenly.
  - **Git Re-Basin §5.4** (Ainsworth et al., ICLR 2023): the same split, both ways round.

**Our split.** Each specialist gets `key_share` of its own class, the rest of the other specialist's class, and half of Other. The two parts don't overlap and together are exactly the joint model's 26,145 training rows.

| Model | Key share | A rows | B rows | Other rows | Total |
|---|---:|---:|---:|---:|---:|
| Specialist A | 50% | 3,224 | 2,955 | 6,893 | 13,072 |
| Specialist B | 50% | 3,224 | 2,955 | 6,894 | 13,073 |
| Specialist A | 80% | 5,158 | 1,182 | 6,893 | 13,233 |
| Specialist B | 80% | 1,290 | 4,728 | 6,894 | 12,912 |
| Specialist A | 95% | 6,125 | 296 | 6,893 | 13,314 |
| Specialist B | 95% | 323 | 5,614 | 6,894 | 12,831 |
| Joint | – | 6,448 | 5,910 | 13,787 | 26,145 |

A = `DIFFERENT_METHOD_SAME_ARGS`, B = `CHANGE_IDENTIFIER`, Other = the 11 other bug types.

- **How rows are assigned:** `common.specialist_rows` runs scikit-learn's `train_test_split` per class, with seed 42.
  - Other is split stratified by bug type, so each of its 11 types differs by at most one row between the two specialists.
  - Validation and test rows stay separated by project, as before.
- **Training:**
  - same 3 labels for all models, with the model's own cross-entropy loss (HF `Trainer`, no class weights);
  - the frozen shared 3-class head from `models/base/` and the `text_edit` input;
  - the optimiser settings of pilot report §3.2;
  - up to 20 epochs, with early stopping on validation macro-F1 (patience 5).
- **Validation:** the same 2,838 rows with all 3 labels, for every model.
- **Merging:** mergekit with the pilot's four methods and grids (weight average, task arithmetic, TIES, DARE-TIES), each tuned on validation.
  - **Headline merge** = the method with the best *validation* macro-F1 (`common.headline_merge`), so no merge is picked on test.
- **Evaluation:** the same 7,615 test rows (source fold 0), read only by `src/evaluate.py`.
  - **New baseline, the ensemble:** the mean of the two specialists' probabilities. It needs both models at prediction time; Git Re-Basin and ZipIt! use it as the bound for a merge.
- **Three questions, fixed before running:**
  1. Did the skew make specialists?
  2. How close is the headline merge to the joint model and to the ensemble?
  3. Does specialising change the result (vs. the 50% control)?

## 2. Training

| Model | Key share | Rows | Epochs run | Best epoch | Val macro-F1 | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| Specialist A | 50% | 13,072 | 20 | 20 | 0.9779 | 12.5 |
| Specialist B | 50% | 13,073 | 20 | 18 | 0.9797 | 12.5 |
| Specialist A | 80% | 13,233 | 11 | 6 | 0.9721 | 6.9 |
| Specialist B | 80% | 12,912 | 16 | 11 | 0.9659 | 10.4 |
| Specialist A | 95% | 13,314 | 12 | 7 | 0.9466 | 7.6 |
| Specialist B | 95% | 12,831 | 17 | 12 | 0.9627 | 10.3 |
| Joint | – | 26,145 | 20 | 19 | 0.9890 | 22.5–23.7 |

- The joint model doesn't depend on the key share. It came out **bit-identical** in all three runs: the same test probabilities, checked by `compare_runs.py`.
- The 50% specialists and the joint model reached the 20-epoch limit (see §6).

## 3. Did the skew make specialists?

Test set:

| Key share | Model | A recall | A precision | A F1 | B recall | B precision | B F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 50% | Specialist A | 0.978 | 0.964 | 0.971 | 0.838 | 0.981 | 0.904 |
| 50% | Specialist B | 0.980 | 0.985 | 0.983 | 0.889 | 0.970 | 0.928 |
| 80% | Specialist A | **0.982** | 0.938 | 0.959 | 0.799 | 0.969 | 0.876 |
| 80% | Specialist B | 0.954 | 0.987 | 0.970 | **0.858** | 0.972 | 0.912 |
| 95% | Specialist A | **0.976** | 0.909 | 0.941 | 0.606 | 0.997 | 0.754 |
| 95% | Specialist B | 0.921 | 0.967 | 0.943 | **0.856** | 0.939 | 0.896 |
| – | Joint | 0.984 | 0.987 | 0.986 | 0.896 | 0.983 | 0.938 |

- **Yes, in recall.** At 80% and 95%, each specialist finds more of its own class than the other specialist does.
- **Losing B rows hurts much more than losing A rows.**
  - With only 296 B rows (95%), Specialist A finds 61% of the B rows and sends 503 of the 1,644 to Other.
  - With only 323 A rows, Specialist B still finds 92% of the A rows.
  - B is the hard class for every model; even the joint model's B F1 is only 0.938. A is easy.
- **Specialist A pays for its A recall in precision.** It labels B rows as A (96 at 80%, 145 at 95%), so its F1 on A is no higher than Specialist B's.
- **Neither specialist matches the joint model on any class.**
- **The specialists' encoder changes point in more different directions as the skew grows** (τ = fine-tuned weights − base weights, over the encoder):

  | Key share | cos(τ_A, τ_B) | Shared weights moved in opposite directions |
  |---:|---:|---:|
  | 50% | 0.40 | 30% |
  | 80% | 0.21 | 35% |
  | 95% | 0.13 | 37% |

- **Run-to-run spread:** in the 50% run, both specialists have the same class mix, yet Specialist B beats Specialist A by 0.013 macro-F1 (0.961 vs 0.948). That is the spread from different rows and training lengths alone.

## 4. How close is the merge to the joint model and the ensemble?

Test set, 7,615 rows. CIs: paired percentile bootstrap, 1,000 resamples. ★ = headline merge (best on validation). For reference, TF-IDF + logistic regression scores 0.637 and the majority class 0.246.

**Macro-F1 [95% CI] (merge settings chosen on validation):**

| Model | 50% | 80% | 95% |
|---|---|---|---|
| Specialist A | 0.948 [0.943, 0.954] | 0.934 [0.927, 0.940] | 0.879 [0.871, 0.887] |
| Specialist B | 0.961 [0.956, 0.966] | 0.949 [0.944, 0.954] | 0.934 [0.927, 0.940] |
| **Joint** | **0.967** [0.962, 0.971] | **0.967** [0.962, 0.971] | **0.967** [0.962, 0.971] |
| Ensemble | 0.961 [0.956, 0.966] | 0.950 [0.944, 0.955] | 0.940 [0.934, 0.946] |
| Merged: weight average | 0.958 [0.952, 0.962] | 0.939 [0.932, 0.945] | 0.884 [0.876, 0.892] |
| Merged: task arithmetic | 0.970 [0.966, 0.974] (λ 0.9) | 0.951 [0.945, 0.956] (λ 0.7) | 0.924 [0.917, 0.930] (λ 0.8) |
| Merged: TIES | 0.970 [0.966, 0.974] (d 0.5, λ 1.25) | **0.953** ★ [0.948, 0.958] (d 0.5, λ 1.25) | **0.927** ★ [0.920, 0.933] (d 1.0, λ 1.25) |
| Merged: DARE-TIES | **0.968** ★ [0.963, 0.972] (d 0.3, λ 1.0) | 0.952 [0.947, 0.957] (d 0.9, λ 1.25) | 0.928 [0.922, 0.934] (d 0.9, λ 1.25) |

**Δ macro-F1 vs the joint model [95% CI]:**

| Model | 50% | 80% | 95% |
|---|---|---|---|
| Specialist A | −0.019 [−0.023, −0.014] | −0.033 [−0.039, −0.028] | −0.088 [−0.096, −0.080] |
| Specialist B | −0.006 [−0.009, −0.002] | −0.018 [−0.022, −0.014] | −0.033 [−0.039, −0.028] |
| Ensemble | −0.006 [−0.009, −0.002] | −0.017 [−0.021, −0.014] | −0.027 [−0.031, −0.022] |
| Merged: weight average | −0.009 [−0.013, −0.006] | −0.028 [−0.033, −0.024] | −0.083 [−0.091, −0.075] |
| Merged: task arithmetic | +0.003 [−0.001, +0.007] | −0.016 [−0.021, −0.012] | −0.043 [−0.049, −0.037] |
| Merged: TIES | +0.003 [+0.000, +0.006] | −0.014 [−0.018, −0.010] | −0.040 [−0.046, −0.034] |
| Merged: DARE-TIES | +0.001 [−0.003, +0.004] | −0.015 [−0.019, −0.011] | −0.038 [−0.044, −0.033] |

**Δ macro-F1 vs the ensemble [95% CI]:**

| Merge | 50% | 80% | 95% |
|---|---|---|---|
| Weight average | −0.004 [−0.006, −0.001] | −0.011 [−0.015, −0.007] | −0.056 [−0.064, −0.049] |
| Task arithmetic | +0.009 [+0.005, +0.013] | +0.001 [−0.003, +0.005] | −0.016 [−0.022, −0.010] |
| TIES | +0.009 [+0.005, +0.012] | +0.003 [−0.001, +0.007] | −0.013 [−0.019, −0.007] |
| DARE-TIES | +0.006 [+0.003, +0.010] | +0.003 [−0.001, +0.007] | −0.012 [−0.017, −0.006] |

**Accuracy / macro-AUC:**

| Model | 50% | 80% | 95% |
|---|---|---|---|
| Specialist A | 0.957 / 0.989 | 0.947 / 0.990 | 0.909 / 0.975 |
| Specialist B | 0.966 / 0.986 | 0.956 / 0.987 | 0.945 / 0.983 |
| Joint | 0.971 / 0.992 | 0.971 / 0.992 | 0.971 / 0.992 |
| Ensemble | 0.967 / 0.992 | 0.957 / 0.993 | 0.951 / 0.991 |
| Merged: weight average | 0.964 / 0.992 | 0.948 / 0.977 | 0.905 / 0.961 |
| Merged: task arithmetic | 0.973 / 0.982 | 0.958 / 0.984 | 0.940 / 0.983 |
| Merged: TIES | 0.974 / 0.988 | 0.959 / 0.987 | 0.943 / 0.983 |
| Merged: DARE-TIES | 0.972 / 0.991 | 0.959 / 0.987 | 0.944 / 0.984 |

**Ranking of the merges.**
- TIES ≈ DARE-TIES ≥ task arithmetic > plain weight average, at every share.
- **The plain average suffers most from skew.** It is 0.04 below the other merges at 95%, against about 0.01 at 50% and 80%.
- The weight average is task arithmetic with λ 0.5: it keeps only half of each specialist's change. Keeping more (λ 0.8 for task arithmetic, λ 1.25 for TIES) recovers most of that 0.04.
- At 95%, TIES chose density 1.0, which means no trimming. So its gain there comes from the sign election and the larger λ, not from dropping small changes.

**Where the merges lose: class B rows.** 1,644 test rows are class B.

| B rows predicted as … | Key share | Spec A | Spec B | Joint | Ensemble | Weight avg. | TA | TIES | DARE-TIES |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Other | 50% | 211 | 162 | 153 | 153 | 177 | 141 | 137 | 148 |
| Other | 80% | 234 | 215 | 153 | 220 | 261 | 203 | 219 | 217 |
| Other | 95% | 503 | 194 | 153 | 217 | 486 | 286 | 268 | 258 |
| A | 50% | 55 | 21 | 18 | 38 | 35 | 11 | 20 | 18 |
| A | 80% | 96 | 18 | 18 | 39 | 17 | 29 | 26 | 27 |
| A | 95% | 145 | 43 | 18 | 65 | 14 | 96 | 101 | 101 |

- **At 95%, the merges' B recall (0.77–0.78) lies between Specialist A's (0.61) and Specialist B's (0.86).** Merging dilutes Specialist B's skill on B with Specialist A's lack of it.
- **Class A survives the merge almost intact:** TIES A recall is 0.973 at 95%, against 0.984 for the joint model.

**AUC behaves differently from F1.**
- At 80% and 95%, every merge has a lower macro-AUC than the joint model: −0.005 to −0.031, all CIs exclude 0.
- At 50%, task arithmetic and TIES are lower (−0.011 and −0.004), even though their F1 is the best of all models. The weight average and DARE-TIES are level with the joint model.
- The ensemble is level with the joint model at every share (at 95%: −0.001 [−0.003, +0.001]).
- The merge settings were chosen on F1, not AUC.
- I checked one explanation, merged probabilities saturating at 1, and it doesn't hold: no test row's top probability reaches 1 − 10⁻⁶. The cause is still open.
- One caveat applies to every model: bf16 inference makes scores coarse. About 96% of the joint model's per-class test scores share their exact value with another row, which limits how finely AUC can rank.

## 5. Does specialising change the result?

Paired Δ macro-F1 against the 50% control, on the same test rows and the same bootstrap resamples:

| Model | 80% − 50% [95% CI] | 95% − 50% [95% CI] |
|---|---|---|
| Specialist A | −0.014 [−0.019, −0.009] | −0.069 [−0.077, −0.062] |
| Specialist B | −0.012 [−0.017, −0.007] | −0.028 [−0.034, −0.023] |
| Ensemble | −0.012 [−0.016, −0.008] | −0.021 [−0.026, −0.016] |
| Merged: weight average | −0.019 [−0.024, −0.014] | −0.074 [−0.082, −0.066] |
| Merged: task arithmetic | −0.020 [−0.025, −0.015] | −0.046 [−0.052, −0.040] |
| Merged: TIES | −0.017 [−0.022, −0.013] | −0.043 [−0.049, −0.037] |
| Merged: DARE-TIES | −0.016 [−0.020, −0.011] | −0.039 [−0.045, −0.034] |
| **Headline merge** | **−0.015 [−0.019, −0.011]** | **−0.040 [−0.047, −0.035]** |

- **Skew makes every model worse, and more skew makes it worse still.** None of the CIs include 0.
- **The merges lose about twice as much as the ensemble** (95%: −0.039 to −0.046 vs −0.021).
  - Keeping both specialists copes better with skew than merging them.
  - Without skew, it is the other way round: the three task-vector merges (TA, TIES, DARE-TIES) beat the ensemble by +0.006 to +0.009.

## 6. What this does and doesn't show

**What it shows:**

1. **Merging degrades step by step as the skew grows.**
   - 50%: matches the joint model.
   - 80%: as good as both specialists side by side, better than either, 0.014 below the joint model.
   - 95%: worse than both side by side, no better than the better specialist alone, 0.040 below the joint model.
2. **This fits the literature.**
   - At 80%, the merges beat the individual models, as RegMean found for its 80% split.
   - The merge stays below a model trained on all the data, as in Git Re-Basin §5.4.
   - With fully disjoint classes, plain weight-space merging collapses (ZipIt!; the sibling project's step 9). The 95% run is on the way there: the plain average is already close to the weaker specialist.
3. **TIES and DARE-TIES are the right default under skew,** and the plain average is the wrong one. Most of the difference comes from keeping more of each specialist's change (λ above 0.5).

**Limits:**

1. **One seed, one split per share.**
   - The CIs cover test-set sampling only.
   - The 0.013 gap between the two 50% specialists shows that single models trained on different rows vary by about that much.
   - The 95% gap to the joint model (−0.040) is well beyond that spread.
   - The 80% gap (−0.014) is about the same size, and so are the differences between merge methods (for example TIES vs DARE-TIES). Those need several seeds.
2. **Training length.**
   - The 80% and 95% specialists stopped early, at 11–17 epochs.
   - The 50% specialists and the joint model ran to the 20-epoch limit (best epochs 20, 18 and 19).
   - Their validation F1 was flat at the end (joint 0.9889–0.9890 over epochs 18–20), so more epochs would probably add little. This is not checked.
3. **The skew hits the two classes unequally.** Removing B rows costs far more than removing A rows, because B is the harder class. So "95%" is a much harder setting for Specialist A than for Specialist B.
4. **Split by row.** Rows of one project can go to both specialists (training only). A split by project would be closer to "each team owns its projects".
5. **Don't compare numbers with the pilot report.**
   - The joint model here scores 0.967 on test; the pilot's scored 0.956.
   - The cause is early stopping. The pilot's joint run stopped at epoch 10 (best epoch 5, validation 0.980). Here, validation F1 beat its earlier best at epoch 8, so training continued, and it rose to 0.989.
   - The only change to its training code is the loss call: the model's built-in cross-entropy instead of the pilot's own function with all weights 1, which computes the same loss. The training losses agree closely (0.773 vs 0.770 after epoch 1).
   - This shows that a single run with patience-5 early stopping is sensitive to small numerical differences.
6. **Only weight-only merge methods were tried.** RegMean and Fisher merging, which use data statistics, are not in mergekit 0.1.5. RegMean was designed for and tested on this label-skew setting.

## 7. Suggested next steps

1. **Seeds:** 3 seeds for each share (about 10 h for all three shares, or 7 h for 80% and 95% only). This checks whether the trend and the gaps hold up, and measures the spread between merge methods.
2. **Split by project:** a more realistic "two teams" setting.
3. **A data-aware merge (RegMean)**, which targets exactly the B loss seen here. It is not in mergekit; its authors publish code (`github.com/bloomberg/dataless-model-merging`), so it would mean adding a second library.

## Reproduce

```
KEY_SHARE=0.5  bash src/run_pilot.sh          # ~75 min, one free GPU
KEY_SHARE=0.8  bash src/run_pilot.sh          # ~65 min
KEY_SHARE=0.95 bash src/run_pilot.sh          # ~65 min
.venv/bin/python src/compare_runs.py --runs runs/<time>_k95 runs/<time>_k80 runs/<time>_k50 > reports/key_share_comparison.md
```

The training rows, models, merges and test predictions are deterministic. Rerunning gives bit-identical models: the joint model came out identical in all three runs.
