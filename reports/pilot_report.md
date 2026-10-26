# Pilot: merging two bug-class specialists vs. a joint model (ManySStuBs4J + CodeBERT)

> **Superseded design (2026-10-25).** This report covers the first design: specialists trained on the same rows, differing only in loss weights. The project now uses a **label-skewed data split** instead (see `reports/label_skew_report.md`), and `src/` no longer contains the loss-weighting code. The exact code that produced this run is kept in `runs/2026-10-25_01-10-49/code/`; run it from a copy placed at `src/` to reproduce this report.

Run folder: **`runs/2026-10-25_01-10-49/`** (2026-10-25, one A100, about 70 min end to end).
Every table of the run: `runs/2026-10-25_01-10-49/summary.md` (made by `src/report.py`). Per-row test probabilities of every model: `results/test_probs.parquet`.

## Short answer

- **All three trained models reach about 0.96 macro-F1 on the untouched test set.** Specialist A 0.966, Specialist B 0.965, joint baseline 0.956. TF-IDF + logistic regression reaches 0.637.
- **Every merged model is at least as good as the joint baseline, and three of the four are better.**

  | Merged model | Macro-F1 | Difference to joint |
  |---|---:|---|
  | Plain average | 0.959 | +0.003, not significant |
  | Task arithmetic | 0.967 | +0.011 |
  | TIES | 0.969 | +0.013 |
  | DARE-TIES | 0.971 | +0.015, 95% CI [+0.011, +0.019] |

  Macro-AUC rises from 0.995 (joint) to 0.997 for every merge.
- **DARE-TIES is also the only merge that beats the best single specialist** by more than test-set noise: +0.005 [+0.001, +0.009] against Specialist A.
- **Most of the gain is on the hardest case:** class B (`CHANGE_IDENTIFIER`) rows that a model calls "Other". The joint model makes 196 such errors, DARE-TIES 116.
- **Read this with care.** Both specialists learn the *same* 3-class task on the *same* rows; they differ only in which class the loss stresses. Merging them therefore behaves like a "model soup" of two fine-tunings of one task, not like combining two different skills. The result is from one split and one seed, and the confidence intervals cover only test-set sampling (see "What this does and doesn't show").

## 1. Task and data

| Label | Bug type(s) | Train | Val | Test |
|---|---|---:|---:|---:|
| 0 = A | `DIFFERENT_METHOD_SAME_ARGS` | 6,448 | 652 | 1,517 |
| 1 = B | `CHANGE_IDENTIFIER` | 5,910 | 655 | 1,644 |
| 2 = Other | the other 11 bug types | 13,787 | 1,531 | 4,454 |
| | **rows** | **26,145** | **2,838** | **7,615** |

- **Source:** the full ManySStuBs4J dataset as cleaned by `../merge-defect-pred`, 36,598 bug locations (`data/SOURCE.md` has the path and MD5).
  - Duplicates and mirror/fork copies of a project were removed, and mirrors share one `split_group`.
  - The 3 declaration bug types (`CHANGE_MODIFIER`, `ADD/DELETE_THROWS_EXCEPTION`) were already excluded there, so Other covers 11 types. Their counts per split are in `reports/data_summary.md`.
- **Model input (`text_edit`):** the buggy line with the changed node wrapped in `<bug> … </bug>`, ±3 context lines in `<ctx> … </ctx>`, and the fixed node in `<fix> … </fix>`.
  - Median length is 95 tokens; 1.7% of rows are longer than 256 tokens and are truncated.
  - The fixed node is included because the bug type describes the fix. In the sibling project, buggy-side-only input capped method-call classes near 0.47 macro-F1 (its step-7 report).
- **One fixed split, read from the `split` column of `data/pilot.parquet` by every script:**
  - **Test** = fold 0 of the sibling's 5 folds (scikit-learn `StratifiedGroupKFold`, grouped by `split_group`, stratified by bug type).
  - **Validation** = the remaining folds split into 10 parts with `StratifiedGroupKFold`, grouped by `split_group` and stratified by the 3-class label. We use the first part that contains no split group larger than 5% of the pool, so the two huge projects (IntelliJ, Liferay) can't dominate early stopping.
  - **Train** = everything else.
  - No project appears in two splits (checked).
- **Test is untouched:** only `src/evaluate.py` reads it, once, after every choice (early stopping, merge settings) has been made on validation.

## 2. Pipeline

```
ManySStuBs4J (cleaned, 36,598 rows)
  └─ prepare_data.py ─ 3 labels (A / B / Other) + one train / val / test split
make_base.py ─ CodeBERT + 8 marker tokens + ONE 3-class head (seed 42)  =  models/base/
  ├─ train.py --model spec_a   loss weights A×3   ─┐
  ├─ train.py --model spec_b   loss weights B×3   ─┼─ same rows, same order, same settings
  └─ train.py --model joint    loss weights 1,1,1 ─┘  head frozen, encoder trained
merge.py (mergekit) ─ spec_a + spec_b → weight average, task arithmetic, TIES, DARE-TIES
                      settings chosen on validation macro-F1
evaluate.py ─ every model, the same test rows, the same metric code (+ majority, TF-IDF baselines)
report.py ─ tables (runs/<time>/summary.md)
```

`bash src/run_pilot.sh` runs all of it on one free GPU. `SMOKE=1` runs an 8-minute end-to-end check.

**Libraries** (existing implementations are used everywhere; there is no hand-written training loop or merge code):

| Step | Library |
|---|---|
| Fine-tuning, early stopping, inference | Hugging Face `transformers` 5.20 (`Trainer`, `EarlyStoppingCallback`) |
| Tokenising | `datasets` 5.1 |
| Merging | `mergekit` 0.1.5 (`run_merge`, architecture `RobertaForSequenceClassification`) |
| Splits, metrics, baselines | scikit-learn 1.9 (`StratifiedGroupKFold`, `precision_recall_fscore_support`, `roc_auc_score`, TF-IDF, `LogisticRegression`) |
| Confidence intervals | SciPy 1.17 (`scipy.stats.bootstrap`) |
| Deep learning | PyTorch 2.14 (CUDA 12.6) |

## 3. Configuration

### 3.1 Shared starting checkpoint (`models/base/`)

- `microsoft/codebert-base` (RoBERTa, 125M parameters) as `RobertaForSequenceClassification` with 3 outputs.
- 8 marker tokens added as single special tokens (ids 50265–50272); the embedding matrix is resized once.
- **One 3-class head** (`dense` 768→768 + `out_proj` 768→3), created once with seed 42 and **frozen in every model**.
  - Only the encoder is fine-tuned, so all models share the identical head. That makes the merged encoder fully compatible with it: no head matching or head merging is needed.
  - After every merge the head came out bit-identical (checked). The sibling project measured the cost of a frozen head at ≤ 0.02 macro-F1 (its gate G4e).

### 3.2 Training (identical for the three models except the loss weights)

| Setting | Value |
|---|---|
| Optimiser | AdamW (`adamw_torch_fused`), lr 2e-5, weight decay 0.01, gradient clipping 1.0 |
| Schedule | linear decay, 10% linear warm-up |
| Batch / max length | 32 / 256 tokens, dynamic padding |
| Precision | bf16 autocast (weights stored in fp32) |
| Epochs | up to 20; validation every epoch; early stopping on **validation macro-F1** with patience 5; best epoch restored |
| Data order | same 26,145 training rows, same shuffle (seed 42) for all three models |
| Determinism | `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; a rerun gives bit-identical weights (checked) |
| Loss | cross-entropy with class weights, `sum(w[y]·CE) / batch rows`; weights rescaled so the mean weight per training row is 1 |

| Model | Emphasis | Loss weights A / B / Other | Epochs run | Best epoch | Val macro-F1 | Minutes |
|---|---|---|---:|---:|---:|---:|
| Specialist A | A × 3 | 2.009 / 0.670 / 0.670 | 11 | 6 | 0.9815 | 13.2 |
| Specialist B | B × 3 | 0.689 / 2.066 / 0.689 | 16 | 11 | 0.9851 | 19.6 |
| Joint baseline | none (natural distribution) | 1 / 1 / 1 | 10 | 5 | 0.9801 | 11.9 |

### 3.3 Merging (mergekit)

- Task vectors are taken over the encoder: τ_A = θ_A − θ_base and τ_B = θ_B − θ_base, over all 197 floating-point `roberta.*` tensors (124M weights), embeddings included.
- The frozen head's task vector is zero, so every method returns the base head unchanged.

| Merged model | mergekit `merge_method` | What it computes | Grid (searched on validation) | Chosen |
|---|---|---|---|---|
| Weight average | `linear` (weights 0.5 / 0.5) | (θ_A + θ_B) / 2 | – | – |
| Task arithmetic | `task_arithmetic` | θ_base + λ (τ_A + τ_B) | λ ∈ {0.1, …, 1.0} (10) | **λ 0.6** |
| TIES | `ties`, `normalize: true` | per tensor: keep the top-`density` share of each τ by magnitude, elect the sign of their sum, average the entries that agree, then θ_base + λ · that | density {0.1, 0.2, 0.3, 0.5, 0.7, 1.0} × λ {0.5, 0.75, 1, 1.25, 1.5, 2} (36) | **density 0.5, λ 1.0** |
| DARE-TIES | `dare_ties`, `normalize: true` | per tensor: drop entries at random (keep share `density`, seed 42), rescale the rest to the same L1 norm, then the same sign election and disjoint mean as TIES | density {0.1, 0.3, 0.5, 0.7, 0.9} × λ as TIES (30) | **density 0.9, λ 1.0** |

- `normalize: true` is set for DARE-TIES too (mergekit's default for it is a *sum* of the agreeing entries), so TIES and DARE-TIES differ only in how entries are dropped.
- **Selection rule:** highest validation macro-F1; ties go to the first setting in grid order. The chosen setting is merged again, and it must reproduce the same validation score (checked; this also confirms DARE's random drop is reproducible).

**How sensitive the methods are to their settings** (validation macro-F1; full grids in `summary.md`):

| Task arithmetic | λ 0.3 | 0.4 | 0.5 (= average) | **0.6** | 0.8 | 1.0 (= plain sum) |
|---|---:|---:|---:|---:|---:|---:|
| Validation macro-F1 | 0.850 | 0.966 | 0.984 | **0.989** | 0.984 | 0.980 |

- **Task arithmetic:** too little of the task vectors (λ ≤ 0.4) quickly falls back toward the untrained model. From λ 0.5 to 1.0 everything stays within 0.01 of the best.
- **TIES:** stable at λ 1.0 for every density (0.967–0.990).
- **DARE-TIES:** fine at λ 0.75–1.0. With low density it needs a smaller λ, because the L1 rescaling enlarges the kept entries.

### 3.4 Evaluation

- **Same test rows** (7,615) and the **same code path** for every model: `Trainer.predict` → softmax → `common.metrics`.
- **Metrics:**
  - accuracy;
  - precision, recall and F1 per class (A, B, Other) and their unweighted macro mean;
  - one-vs-rest **AUC** per class from the softmax probabilities, and their macro mean;
  - 3×3 confusion matrices.
  - The headline numbers are recomputed independently with scikit-learn (`f1_score(average="macro")`, `roc_auc_score(multi_class="ovr")`) and match.
- **Uncertainty:** `scipy.stats.bootstrap`, 1,000 resamples of the test rows, percentile 95% CI. Every call uses the same seed, so all models see the same resamples and the differences are *paired*.
- **Reference rows:**
  - majority class;
  - TF-IDF word 1–2-grams + character 2–4-grams with logistic regression, trained on the train rows;
  - CodeBERT with the frozen head and no fine-tuning (floor).

## 4. Results (untouched test set, 7,615 rows)

### 4.1 Main table

| Model | Accuracy | Macro precision | Macro recall | Macro F1 [95% CI] | Macro AUC [95% CI] | Δ macro F1 vs joint [95% CI] |
|---|---:|---:|---:|---|---|---|
| Majority class | 0.5849 | 0.1950 | 0.3333 | 0.2460 | 0.5000 | – |
| TF-IDF + logistic regression | 0.7136 | 0.6802 | 0.6147 | 0.6374 [0.625, 0.650] | 0.8536 [0.847, 0.861] | −0.319 |
| CodeBERT, no fine-tuning | 0.1992 | 0.0664 | 0.3333 | 0.1107 | 0.4918 | −0.845 |
| Specialist A (A × 3) | 0.9715 | 0.9689 | 0.9630 | 0.9657 [0.961, 0.970] | 0.9942 [0.993, 0.996] | +0.0096 [+0.005, +0.015] |
| Specialist B (B × 3) | 0.9694 | 0.9745 | 0.9568 | 0.9648 [0.960, 0.969] | 0.9942 [0.993, 0.996] | +0.0086 [+0.005, +0.013] |
| **Joint baseline** | 0.9634 | 0.9704 | 0.9454 | **0.9561** [0.951, 0.961] | 0.9946 [0.993, 0.996] | – |
| Merged: weight average | 0.9645 | 0.9701 | 0.9492 | 0.9589 [0.954, 0.964] | 0.9965 [0.996, 0.997] | +0.0027 [−0.002, +0.007] |
| Merged: task arithmetic | 0.9708 | 0.9758 | 0.9591 | 0.9669 [0.962, 0.971] | 0.9972 [0.996, 0.998] | +0.0108 [+0.007, +0.015] |
| Merged: TIES | 0.9728 | 0.9776 | 0.9615 | 0.9691 [0.965, 0.973] | 0.9970 [0.996, 0.998] | +0.0129 [+0.009, +0.017] |
| **Merged: DARE-TIES** | **0.9747** | **0.9787** | **0.9644** | **0.9711** [0.967, 0.975] | 0.9969 [0.996, 0.998] | **+0.0150** [+0.011, +0.019] |

- **AUC:** compared with the joint model, every merged model gains +0.0019 to +0.0025 macro-AUC (all CIs exclude 0). The specialists are level with the joint model (−0.0004 / −0.0005, CIs include 0).
- **Paired differences between models** (macro-F1 on the same test rows; computed from `test_probs.parquet` with the same bootstrap):

| Comparison | Δ macro F1 [95% CI] | Rows predicted differently |
|---|---|---:|
| DARE-TIES − TIES | +0.0021 [+0.0010, +0.0032] | 16 |
| TIES − task arithmetic | +0.0021 [+0.0009, +0.0035] | 19 |
| Task arithmetic − weight average | +0.0081 [+0.0054, +0.0108] | 66 |
| Task arithmetic − Specialist A | +0.0012 [−0.0028, +0.0049] | 150 |
| TIES − Specialist A | +0.0034 [−0.0005, +0.0070] | 145 |
| **DARE-TIES − Specialist A** (best specialist) | **+0.0054 [+0.0012, +0.0094]** | 161 |
| DARE-TIES − Specialist B | +0.0064 [+0.0030, +0.0097] | 122 |
| Specialist A − Specialist B | +0.0009 [−0.0031, +0.0054] | 182 |

### 4.2 Per class

| Model | A: P / R / F1 / AUC | B: P / R / F1 / AUC | Other: P / R / F1 / AUC |
|---|---|---|---|
| Specialist A | 0.970 / **0.990** / 0.980 / 0.999 | 0.961 / 0.912 / 0.936 / 0.986 | 0.976 / 0.987 / 0.981 / 0.997 |
| Specialist B | 0.984 / 0.993 / 0.989 / 0.999 | 0.977 / **0.884** / 0.929 / 0.988 | 0.962 / 0.993 / 0.977 / 0.996 |
| Joint baseline | 0.972 / 0.986 / 0.979 / 0.999 | 0.985 / 0.855 / 0.915 / 0.989 | 0.954 / 0.996 / 0.974 / 0.995 |
| Merged: weight average | 0.981 / 0.968 / 0.975 / 0.998 | 0.973 / 0.888 / 0.928 / 0.995 | 0.957 / 0.992 / 0.974 / 0.997 |
| Merged: task arithmetic | 0.989 / 0.980 / 0.984 / 0.998 | 0.975 / 0.906 / 0.939 / 0.996 | 0.964 / 0.992 / 0.978 / 0.998 |
| Merged: TIES | 0.988 / 0.982 / 0.985 / 0.999 | 0.979 / 0.910 / 0.943 / 0.994 | 0.966 / 0.993 / 0.979 / 0.998 |
| Merged: DARE-TIES | 0.988 / 0.982 / 0.985 / 0.998 | 0.979 / 0.919 / **0.948** / 0.995 | 0.969 / 0.993 / 0.981 / 0.997 |

**Errors by kind** (from the confusion matrices; rows = true class):

| Model | A → B | A → Other | B → A | **B → Other** | Other → A | Other → B | Total errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Specialist A | 8 | 8 | 42 | 102 | 4 | 53 | 217 |
| Specialist B | 1 | 9 | 24 | 166 | 0 | 33 | 233 |
| Joint baseline | 3 | 19 | 43 | **196** | 0 | 18 | 279 |
| Merged: weight average | 3 | 45 | 29 | 156 | 0 | 37 | 270 |
| Merged: task arithmetic | 3 | 28 | 16 | 139 | 0 | 36 | 222 |
| Merged: TIES | 1 | 27 | 18 | 130 | 0 | 31 | 207 |
| Merged: DARE-TIES | 1 | 27 | 18 | **116** | 0 | 31 | **193** |

- **B → Other is the main error for every model.** That is `CHANGE_IDENTIFIER` rows taken for one of the other 11 types; the sibling project found that 58% of `CHANGE_IDENTIFIER` nodes are method calls, like several Other types.
- **The merges mostly fix this error:** DARE-TIES makes 80 fewer B → Other errors than the joint model, and its total errors fall from 279 to 193 (−31%).
- **The emphasis shifts each specialist's precision/recall trade-off as intended.** For the emphasised class, recall goes up and precision goes down compared with the joint model:
  - A: recall 0.990 vs 0.986, precision 0.970 vs 0.972;
  - B: recall 0.884 vs 0.855, precision 0.977 vs 0.985.
- **But the emphasis is not the only difference between runs:** Specialist A, which does *not* stress B, has the best B recall of the three trained models (0.912). Each run also stops at a different epoch (6, 11, 5), so a single seed can't separate the emphasis effect from run-to-run variation.

### 4.3 Task vectors (encoder)

| ‖τ_A‖ | ‖τ_B‖ | ‖τ_joint‖ | cos(τ_A, τ_B) | cos(τ_A, τ_joint) | cos(τ_B, τ_joint) | cos(τ_A + τ_B, τ_joint) | Opposite signs, A vs B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10.57 | 12.19 | 9.68 | 0.28 | 0.36 | 0.41 | 0.48 | 33% |

- **The two specialists end up in clearly different places**, even though they trained on the same rows from the same start. Their task vectors are only weakly aligned (cosine 0.28), and a third of the weights both changed moved in opposite directions.
- **That spread is what makes averaging useful.** Each model's idiosyncratic changes partly cancel, much like two members of an ensemble. TIES and DARE-TIES gain a little more by settling those sign conflicts (+0.002 each, section 4.1).

## 5. What this does and doesn't show

**What it shows**
- **The pipeline works end to end with standard tools.** Two CodeBERT specialists trained from one checkpoint with one frozen 3-class head can be merged by mergekit into one 3-class model without any extra training. The merge matches or beats a jointly trained model on the same untouched test set.
- **The ranking DARE-TIES ≥ TIES ≥ task arithmetic > plain average holds on test**, by small but paired-significant margins.
- **Task arithmetic with λ 0.6 beats plain averaging (λ 0.5) by +0.008.** Keeping slightly more than half of each task vector pays off.

**What it doesn't show (limits of this pilot)**
1. **No "different skills" are combined.** Under the design used here, both specialists learn the full 3-class task on identical data; only the loss emphasis differs. The merge is closer to a *model soup* (averaging fine-tunings of one task, Wortsman et al. 2022) than to merging separate tasks (Ilharco et al. 2023, Yadav et al. 2023). It therefore doesn't answer whether merging works when each specialist sees only its own class, which is the setting that failed in `../merge-defect-pred` (step 9).
2. **The joint baseline is a single model; each merge combines two trained models.** Part of the merge's gain may simply come from combining two models. The direct control is to merge two *joint* models trained with different seeds (no emphasis) and see whether the specialists' emphasis adds anything.
3. **One split and one seed.**
   - The bootstrap CIs cover test-set sampling only, not the variation from retraining.
   - The specialist-vs-joint gap (+0.009) is about the size of what a different seed or stopping epoch could produce: the three trained models stopped at epochs 6, 11 and 5.
4. **Merge settings were chosen on validation from 1–36 options per method;** the joint model had no such choice beyond its epoch. This is the fair protocol (test untouched), but the selection noise is visible:
   - On validation TIES ranked first (0.9898), ahead of task arithmetic (0.9887) and DARE-TIES (0.9884).
   - On test the order of the three is reversed.
5. **Validation scores (~0.98) are higher than test scores (~0.96) for every model.** The test fold has a different project mix and more Other rows (58% vs 54%), and B is harder there (joint B recall: 0.957 val, 0.855 test).
6. **The input includes the fixed node** (`<fix>`), as in the sibling's step 8. It makes the labels learnable, but it means the task is *classifying a known fix*, not predicting a bug type from buggy code alone. `--input buggy` reruns the pilot on the buggy side only.

## 6. Checks performed

| Check | Result |
|---|---|
| No split group in two splits; label counts match the source | pass (`prepare_data.py` asserts) |
| Each marker token is one token id; saved head reloads bit for bit | pass (`make_base.py`) |
| Frozen head unchanged after training (every model) and after every merge | pass (asserted) |
| Rerun of training gives identical predictions | pass (smoke test, max prob diff 0.0) |
| mergekit on Specialist A alone (TA, TIES, DARE-TIES; λ 1, density 1) gives back Specialist A | weights within 9.3e-10, same predicted class on all 2,838 validation rows (max prob diff 0.022 on one borderline row, from bf16 inference) |
| Chosen merge setting re-merged gives the same validation score | pass, all 4 methods |
| Weight average (mergekit `linear`) = task arithmetic at λ 0.5 | same validation score (0.9843), as the formulas require |
| Headline test metrics recomputed with plain scikit-learn calls | match |
| Test rows read only by `evaluate.py` | yes (`load_split("test")` is called nowhere else) |

## 7. Reproduce

```bash
cd /u1/users/scb052/Projects/each-bug-class-predictor-merge
SMOKE=1 bash src/run_pilot.sh                          # ~8-minute end-to-end check
setsid nohup bash src/run_pilot.sh > /dev/null 2>&1 &  # full run on one free GPU (~70 min)
# options: INPUT=buggy  EMPHASIS=<factor>  GPU=<id>  RUN=runs/<time> FROM=<1-6>
```

Environment setup is in `CLAUDE.md`, and pinned versions in `requirements.txt`.

## 8. Suggested next steps

1. **Seed control (most important):** train the joint model with 2–3 more seeds, and merge two joint models with the same mergekit methods. If "joint + joint" merges score like "Specialist A + Specialist B", the gain comes from averaging, not from the emphasis.
2. **Repeat over folds and seeds:** `--test-fold` 1–4 and 3 seeds per model, to get the spread from retraining.
3. **Stronger specialisation:** larger `--emphasis` values (e.g. 10), or the step-9 option "each specialist sees all inputs but is scored only on its own class", to move toward merging genuinely different skills.
4. **Buggy-side-only input** (`INPUT=buggy`), to see whether the conclusions hold when the fix isn't visible.
