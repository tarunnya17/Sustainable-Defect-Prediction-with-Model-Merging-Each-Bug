# Label-skewed specialists: merging vs. a joint model (ManySStuBs4J + CodeBERT)

Runs (2026-10-25, one A100):

| Key share | Run folder | Role | Time |
|---|---|---|---:|
| 80% | `runs/2026-10-25_14-31-52_k80/` | main | 64 min |
| 50% | `runs/2026-10-25_15-35-40_k50/` | control (random halves, no specialisation) | 73 min |

Every table of a run is in `<run>/summary.md` (`src/report.py`). The two runs are compared in `reports/key_share_comparison.md` (`src/compare_runs.py`).

## Short answer

- **With skewed data (80%), the merge does not reach the joint model.**
  - The headline merge (TIES, chosen on validation) scores **0.953** test macro-F1; the joint model scores **0.967**.
  - Δ −0.014 [−0.018, −0.010].
- **But the merge is as good as running both specialists side by side, with one model instead of two.**
  - Against the ensemble (0.950): Δ +0.003 [−0.001, +0.007].
  - It also beats each specialist alone (0.934 and 0.949).
  - So the loss comes from the skewed specialists, not from merging them.
- **With unskewed halves (50% control), the merge matches the joint model.**
  - DARE-TIES 0.968: Δ +0.001 [−0.003, +0.004]. Task arithmetic and TIES reach 0.970.
  - Here merging even beats the ensemble: +0.006 [+0.003, +0.010].
- **The skew costs every model 0.012–0.020 macro-F1** (80% − 50%; every CI excludes 0).
  - Headline merge: −0.015 [−0.019, −0.011].
  - Each specialist gets about 13,000 rows in both runs, so this cost comes from the skew, not from having less data.
- **Most of the loss is on class B (`CHANGE_IDENTIFIER`) rows predicted as Other:** 219 such errors for the 80% merge, 153 for the joint model.
- **Read with care.**
  - This is one seed and one split. The CIs cover only test-set sampling.
  - Two specialists trained on halves with the *same* class mix (the 50% run) still differ by 0.013 macro-F1. Single-model differences of that size are within run-to-run variation.

## 1. Design

**Why the design changed.**
- In the pilot (`reports/pilot_report.md`), both specialists trained on the same rows and differed only in their loss weights. The merge therefore acted like a "model soup".
- The current design is the standard **label-skewed split** of two papers:
  - **RegMean** (Jin et al., ICLR 2023; RoBERTa-base on GLUE): 80% of a "key class" goes into one partition, everything else is split evenly.
  - **Git Re-Basin §5.4** (Ainsworth et al., ICLR 2023): the same split, both ways round.

**Our split.** Each specialist gets `key_share` of its own class, the rest of the other specialist's class, and half of Other. The two parts don't overlap and together are exactly the joint model's 26,145 training rows.

| Training rows | Spec A (80%) | Spec B (80%) | Spec A (50%) | Spec B (50%) | Joint |
|---|---:|---:|---:|---:|---:|
| A (`DIFFERENT_METHOD_SAME_ARGS`) | 5,158 | 1,290 | 3,224 | 3,224 | 6,448 |
| B (`CHANGE_IDENTIFIER`) | 1,182 | 4,728 | 2,955 | 2,955 | 5,910 |
| Other (11 types) | 6,893 | 6,894 | 6,893 | 6,894 | 13,787 |
| **Total** | **13,233** | **12,912** | **13,072** | **13,073** | **26,145** |

- **How rows are assigned:** `common.specialist_rows` runs scikit-learn's `train_test_split` per class, with seed 42.
  - Other is split stratified by bug type, so each of its 11 types differs by at most one row between the two specialists.
  - Validation and test rows stay separated by project, as before.
- **Training:**
  - same 3 labels for all three models, with the model's own cross-entropy loss (HF `Trainer`, no class weights);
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
  3. Does specialising change the result (80% − 50%)?

## 2. Training

| Model | Key share | Rows | Epochs run | Best epoch | Val macro-F1 | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| Specialist A | 80% | 13,233 | 11 | 6 | 0.9721 | 6.9 |
| Specialist B | 80% | 12,912 | 16 | 11 | 0.9659 | 10.4 |
| Specialist A | 50% | 13,072 | 20 | 20 | 0.9779 | 12.5 |
| Specialist B | 50% | 13,073 | 20 | 18 | 0.9797 | 12.5 |
| Joint | – | 26,145 | 20 | 19 | 0.9890 | 22.5 / 23.7 |

- The joint model doesn't depend on the key share. It came out **bit-identical** in both runs: the same test probabilities, checked by `compare_runs.py`.
- The 50% specialists and the joint model reached the 20-epoch limit (see §6).

## 3. Did the skew make specialists?

Test set, 80% run:

| Model | A recall | A precision | A F1 | B recall | B precision | B F1 |
|---|---:|---:|---:|---:|---:|---:|
| Specialist A | **0.982** | 0.938 | 0.959 | 0.799 | 0.969 | 0.876 |
| Specialist B | 0.954 | 0.987 | **0.970** | **0.858** | 0.972 | **0.912** |
| Joint | 0.984 | 0.987 | 0.986 | 0.896 | 0.983 | 0.938 |

- **Yes, in recall:** each specialist finds more of its own class. A recall is 0.982 vs 0.954; B recall is 0.858 vs 0.799.
- **Specialist A pays for it in precision.**
  - It labels 96 B rows as A; Specialist B does that for only 18.
  - So Specialist A's F1 on A (0.959) ends up *lower* than Specialist B's (0.970). Specialist B wins on B in both recall and F1.
- **Neither specialist matches the joint model on any class.** Each saw only 20% of the other's class and half the rows overall.
- **The skew pushes the specialists' encoder changes further apart:**

  | Key share | cos(τ_A, τ_B) | Shared weights moved in opposite directions |
  |---:|---:|---:|
  | 80% | 0.21 | 35% |
  | 50% | 0.40 | 30% |

- **Run-to-run spread:** in the 50% run, both specialists have the same class mix, yet Specialist B beats Specialist A by 0.013 macro-F1 (0.961 vs 0.948). That is the spread from different rows and training lengths alone.

## 4. How close is the merge to the joint model and the ensemble?

Test set, 7,615 rows. CIs: paired percentile bootstrap, 1,000 resamples. ★ = headline merge (best on validation).

**Key share 80%:**

| Model | Accuracy | Macro-F1 [95% CI] | Macro-AUC | Δ F1 vs joint [95% CI] | Δ F1 vs ensemble [95% CI] |
|---|---:|---|---:|---|---|
| TF-IDF + logistic regression | 0.714 | 0.637 [0.625, 0.650] | 0.854 | −0.330 | – |
| Specialist A | 0.947 | 0.934 [0.927, 0.940] | 0.990 | −0.033 [−0.039, −0.028] | – |
| Specialist B | 0.956 | 0.949 [0.944, 0.954] | 0.987 | −0.018 [−0.022, −0.014] | – |
| **Joint** | 0.971 | **0.967** [0.962, 0.971] | 0.992 | – | – |
| Ensemble | 0.957 | 0.950 [0.944, 0.955] | 0.993 | −0.017 [−0.021, −0.014] | – |
| Merged: weight average | 0.948 | 0.939 [0.932, 0.945] | 0.977 | −0.028 [−0.033, −0.024] | −0.011 [−0.015, −0.007] |
| Merged: task arithmetic (λ 0.7) | 0.958 | 0.951 [0.945, 0.956] | 0.984 | −0.016 [−0.021, −0.012] | +0.001 [−0.003, +0.005] |
| **Merged: TIES** ★ (density 0.5, λ 1.25) | 0.959 | **0.953** [0.948, 0.958] | 0.987 | −0.014 [−0.018, −0.010] | +0.003 [−0.001, +0.007] |
| Merged: DARE-TIES (density 0.9, λ 1.25) | 0.959 | 0.952 [0.947, 0.957] | 0.987 | −0.015 [−0.019, −0.011] | +0.003 [−0.001, +0.007] |

**Key share 50% (control):**

| Model | Accuracy | Macro-F1 [95% CI] | Macro-AUC | Δ F1 vs joint [95% CI] | Δ F1 vs ensemble [95% CI] |
|---|---:|---|---:|---|---|
| Specialist A | 0.957 | 0.948 [0.943, 0.954] | 0.989 | −0.019 [−0.023, −0.014] | – |
| Specialist B | 0.966 | 0.961 [0.956, 0.966] | 0.986 | −0.006 [−0.009, −0.002] | – |
| **Joint** | 0.971 | **0.967** [0.962, 0.971] | 0.992 | – | – |
| Ensemble | 0.967 | 0.961 [0.956, 0.966] | 0.992 | −0.006 [−0.009, −0.002] | – |
| Merged: weight average | 0.964 | 0.958 [0.952, 0.962] | 0.992 | −0.009 [−0.013, −0.006] | −0.004 [−0.006, −0.001] |
| Merged: task arithmetic (λ 0.9) | 0.973 | 0.970 [0.966, 0.974] | 0.982 | +0.003 [−0.001, +0.007] | +0.009 [+0.005, +0.013] |
| Merged: TIES (density 0.5, λ 1.25) | 0.974 | 0.970 [0.966, 0.974] | 0.988 | +0.003 [+0.000, +0.006] | +0.009 [+0.005, +0.012] |
| **Merged: DARE-TIES** ★ (density 0.3, λ 1.0) | 0.972 | **0.968** [0.963, 0.972] | 0.991 | +0.001 [−0.003, +0.004] | +0.006 [+0.003, +0.010] |

- **Ranking of the merges:** TIES ≈ DARE-TIES ≥ task arithmetic > plain weight average, in both runs. The plain average is the only merge below the ensemble in both runs.
- **Where the 80% merge loses: B rows predicted as Other.** Class A is almost recovered (TIES A-F1 0.982, joint 0.986).

  | B rows → predicted Other | Spec A | Spec B | Joint | Ensemble | Weight avg. | TA | TIES | DARE-TIES |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | 80% run | 234 | 215 | 153 | 220 | 261 | 203 | 219 | 217 |
  | 50% run | 211 | 162 | 153 | 153 | 177 | 141 | 137 | 148 |

- **AUC behaves differently from F1.**
  - In the 80% run, every merge has a lower macro-AUC than the joint model: −0.005 to −0.015, all CIs exclude 0.
  - In the 50% run, task arithmetic and TIES are lower (−0.011 and −0.004), even though their F1 is the best of all models. The weight average and DARE-TIES are level with the joint model.
  - The ensemble is level with the joint model in both runs.
  - The merge settings were chosen on F1, not AUC.
  - I checked one explanation, merged probabilities saturating at 1, and it doesn't hold: no test row's top probability reaches 1 − 10⁻⁶. The cause is still open.
  - One caveat applies to every model: bf16 inference makes scores coarse. About 96% of the joint model's per-class test scores share their exact value with another row, which limits how finely AUC can rank.

## 5. Does specialising change the result?

Paired Δ macro-F1, 80% run − 50% run, on the same test rows and the same bootstrap resamples:

| Model | Δ (80% − 50%) [95% CI] |
|---|---|
| Specialist A | −0.014 [−0.019, −0.009] |
| Specialist B | −0.012 [−0.017, −0.007] |
| Ensemble | −0.012 [−0.016, −0.008] |
| Merged: weight average | −0.019 [−0.024, −0.014] |
| Merged: task arithmetic | −0.020 [−0.025, −0.015] |
| Merged: TIES | −0.017 [−0.022, −0.013] |
| Merged: DARE-TIES | −0.016 [−0.020, −0.011] |
| **Headline merge** (TIES vs DARE-TIES) | **−0.015 [−0.019, −0.011]** |

- **Skew makes every model worse.** None of the CIs include 0.
- **The merges lose slightly more (−0.015 to −0.020) than the ensemble (−0.012).**
  - Without skew, the three task-vector merges (TA, TIES, DARE-TIES) gain over keeping both models (+0.006 to +0.009).
  - With skew, that advantage shrinks to about zero (TIES +0.003 [−0.001, +0.007]).

## 6. What this does and doesn't show

**What it shows:**

1. **Under the standard 80% label skew, one merged model is about as good as running both specialists, and better than either alone.** RegMean also found that merges beat the individual models under its 80% split.
2. **The merge doesn't reach a model trained on the pooled data** (−0.014). Git Re-Basin's merged model also fell short of its full-data model.
3. **Without skew, merging two half-data models matches the pooled model.** So in this setup, merging loses accuracy only when the specialists' data differ.

**Limits:**

1. **One seed, one split.**
   - The CIs cover test-set sampling only.
   - The 0.013 gap between the two 50% specialists shows that single models trained on different rows vary by about that much.
   - Conclusions about specific methods (for example TIES vs DARE-TIES) need several seeds.
2. **Training length.**
   - The 80% specialists stopped early, at epochs 11 and 16.
   - The 50% specialists and the joint model ran to the 20-epoch limit (best epochs 20, 18 and 19).
   - Their validation F1 was flat at the end (joint 0.9889–0.9890 over epochs 18–20), so more epochs would probably add little. This is not checked.
3. **Split by row.** Rows of one project can go to both specialists (training only). A split by project would be closer to "each team owns its projects", but then the 80/20 shares can only be approximated.
4. **Don't compare numbers with the pilot report.**
   - The joint model here scores 0.967 on test; the pilot's scored 0.956.
   - The cause is early stopping. The pilot's joint run stopped at epoch 10 (best epoch 5, validation 0.980). Here, validation F1 beat its earlier best at epoch 8, so training continued, and it rose to 0.989.
   - The only change to its training code is the loss call: the model's built-in cross-entropy instead of the pilot's own function with all weights 1, which computes the same loss. The training losses agree closely (0.773 vs 0.770 after epoch 1).
   - This shows that a single run with patience-5 early stopping is sensitive to small numerical differences.
5. **Only mergekit's weight-only methods were tried.** Methods that use data statistics, such as RegMean and Fisher merging, were not.

## 7. Suggested next steps

1. **Seeds:** 3 seeds for each share. Run one after another on one GPU, that's about 7 h. This measures the spread and checks whether the −0.014 gap to the joint model and the −0.015 skew cost hold up.
2. **A 95% share:** shows how fast merging degrades as the skew grows.
3. **Split by project:** a more realistic "two teams" setting.

## Reproduce

```
KEY_SHARE=0.8 bash src/run_pilot.sh          # ~65 min, one free GPU
KEY_SHARE=0.5 bash src/run_pilot.sh          # ~75 min
.venv/bin/python src/compare_runs.py --runs runs/<time>_k80 runs/<time>_k50 > reports/key_share_comparison.md
```

The training rows, models, merges and test predictions are deterministic. Rerunning gives bit-identical models: the joint model came out identical in both runs.
