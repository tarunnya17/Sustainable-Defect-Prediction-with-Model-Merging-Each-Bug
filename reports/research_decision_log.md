# Research Decision Log

Project: can one-vs-rest CodeBERT bug-type specialists be weight-merged into one classifier, how close does it get to a jointly trained model, and what does each route cost in energy?

Written 2026-11-26 from the code (`src/`, branch `feat/sustainability-analysis`), all reports in `reports/`, the run outputs in `runs/`, git history, and the sibling project `../merge-defect-pred` (where the data cleaning and several inherited choices come from). Nothing was rerun. Where no reason is written down anywhere, the log says so and gives none.

## How to read this log

- Decisions are numbered **D1–D48** in pipeline order. ⚠ marks a decision listed in §16 (open issues).
- **Basis** says what supports a decision:

| Code | Meaning |
|---|---|
| **L** | Published literature (cited in a project report) |
| **E** | Empirical evidence: a measurement in this project or the sibling project |
| **P** | Established practice, with no specific citation |
| **A** | An assumption or design argument that has not been tested |
| **U** | User decision; no reason recorded |

- "Sibling" = `../merge-defect-pred`. "k = 2" = specialists A and B (3 classes). "k = 3" = A, B and C (4 classes).

---

## 1. Data source and cleaning (inherited from the sibling project)

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D1 | **ManySStuBs4J, large version** (36,598 rows after cleaning, 13 bug types, Java). | Small ManySStuBs4J; other defect datasets (Defects4J, CodeXGLUE defect detection). | Already cleaned in the sibling; largest available version (P). | Results cover only Java single-statement bugs. The labels come from pattern matching on fix commits (Karampatsis & Sutton 2020), so they follow from the edit by rule, not from human judgement. |
| D2 | **Deduplicate, and join mirror/fork projects into one `split_group`.** 10,056 exact copies were dropped. | Deduplicate within each project only; no grouping. | The sibling found mirrors such as `android.platform_frameworks_base` / `aosp-mirror…` with shared commits (E). | Stops the same code from appearing on both sides of a split. Makes the evaluation more valid. |
| D3 | **One label per bug location.** If `CHANGE_IDENTIFIER` co-occurs with a more specific type, the specific type wins; 39 locations that can't be resolved are dropped. | Multi-label task; give `CHANGE_IDENTIFIER` priority. | The raw data tags `CHANGE_IDENTIFIER` onto every `DIFFERENT_METHOD_SAME_ARGS` location (E, sibling `specialist_design.md`). | **Class B (`CHANGE_IDENTIFIER`) is a leftover category**: "an identifier change that fits no other type". In the raw labels, A and B overlap. This helps explain why B is the hardest class. The methodology should say so. |
| D4 | **Drop the 3 declaration types** (5,126 rows). | Keep them with their own input format. | `bugLineNum` often points at an annotation; they would need a separate input format; the two THROWS types are too small for a project split (E, sibling). | "Other" covers 11 types. No claim can be made about declaration bugs. |

## 2. Task definition

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D5 | **3-class task: A, B, Other** (the 11 remaining types pooled into Other). k = 2 first. | All 13 classes; the sibling's 3 groups; one specialist per type. | User design, 2026-10-28 (U). Smallest version of the question. | Other is a mixed majority class (53% of train). Macro-F1 gives Other the same weight as A and B. |
| D6 ⚠ | **A = `DIFFERENT_METHOD_SAME_ARGS`, B = `CHANGE_IDENTIFIER`** (and later C = `CHANGE_NUMERAL`). | Other types; a mix of easy and hard types; several random choices. | **No reason recorded.** Observation: these are the three largest types (8,617 / 8,209 / 4,558 rows). | With the edit input, A is close to decidable by rule (D7). The results may not carry over to small or hard types. |

## 3. Model input

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D7 ⚠ | **`text_edit` input**: the buggy line with `<bug>` markers, ±3 context lines, and the fixed node `<fix> … </fix>`. `INPUT=buggy` exists as a flag but was never used in a full run. | Buggy side only; the full diff. | The label describes the fix; in the sibling's step 7, buggy-only input capped method-call classes near 0.47 macro-F1 (E). | **The task is classifying the type of a known fix, not detecting defects.** In the sibling's step 7, five hand rules on the edit labelled the method-call group at 0.998 macro-F1, and the sibling itself warned the task may be "too easy to show differences between models". The joint model reaches 0.97, so there is little room above it. |
| D8 | **8 marker tokens** added as single special tokens; **max length 256.** | 512 tokens; no markers. | 256 tokens cover 98.3% of rows (1.7% truncated) (E). Same setup as the sibling. | Small effect. |

## 4. Splitting

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D9 ⚠ | **Test = fold 0** of the sibling's 5-fold `StratifiedGroupKFold` (grouped by `split_group`, stratified by bug type). | A random row split; another fold; cross-validation over all 5 folds (as the sibling did). | Projects in the test set are never seen in training (P). **No reason recorded for fold 0** (it is the default). | **76.8% of the 7,615 test rows come from one project, `android.platform_frameworks_base`** (the top 3 projects: 79.3%). No report mentions this. The test class mix also differs from train (A 19.9% vs 24.7%; Other 58.5% vs 52.7%). So the test scores mainly measure one Android codebase. |
| D10 | **Validation = the first of 10 `StratifiedGroupKFold` parts with no project group above 5% of the pool** (2,838 rows, 46 projects). | A random 10% of rows; a fixed project holdout. | So that one huge project can't dominate early stopping (A). IntelliJ and Liferay were excluded. | Validation still has `apache.lucene-solr` at 25.1% (top 3: 51.4%). The same small set drives early stopping, Platt scaling, the merge grid, the headline choice, and checks G1 and G2 (D27). |
| D11 | **One split for every run**; a seed changes only training (batch order, dropout, the "not mine" draw, DARE's random drop). Split, base head and bootstrap stay at 42. | Repeat over folds or splits. | Same test rows, so differences can be paired (A; `energy_plan.md`). | SDs over seeds do not include split-to-split variance. |
| D12 | **Only `evaluate.py` reads test rows**; every choice is made on validation. | – | Avoids test leakage (P). | Well enforced in the code. A strength. |

## 5. Base model and classification head

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D13 | **CodeBERT-base** (125M parameters). | GraphCodeBERT, UniXcoder, CodeT5, larger code models. | Taken over from the sibling; not argued here (P). | Unknown whether the findings hold for other encoders. |
| D14 | **Full fine-tuning** of the encoder, the same method for every model. | LoRA (with the same rank for all models). | Merging works best when all models are fine-tuned the same way (P, sibling design note). | Task vectors span all 124M encoder weights. |
| D15 | **One random 3-output head, created once (seed 42) and frozen in every model.** | Trainable heads placed side by side (failed in sibling steps 4–7); LP-FT (train the head first, then freeze it). | Every merged encoder fits the same head, so heads never need to be merged (A). The sibling measured that freezing the head costs nothing: frozen 0.978 vs trainable 0.969 (E, gate G4e). | Makes merging possible. Output 2 (Other) is trained only by the joint model. |
| D16 | **k = 3 head**: `out_proj` extended to [A, B, new C, Other], the old rows copied. | A new head; retraining A and B. | Lets the k = 2 encoders fit the new head unchanged (A). Checked: logits within 0.0015, same sign on every row (E). | Makes reusing A and B valid. |

## 6. Specialist design

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D17 | **One-vs-rest specialists**: own-class rows ("mine") plus other rows ("not mine"); their real types are never used. | Positive rows only; loss-weighted (pilot); label-skewed (on `main`); one-vs-one; positive-unlabeled. | A model trained only on its own class learns "everything is mine": sibling step 9 (merged 0.43, 100% claims) (E); FedAwS (ICML 2020) and FedOV (ICLR 2023) (L). Chosen by the user 2026-10-28 after a literature check. | The specialists don't collapse (G2 passes at k = 2). But each knows less than in the label-skew design: headline merge 0.909 vs 0.953 at 80% skew (same test rows). |
| D18 ⚠ | **Negative ratio 1:1.** | 2:1 (`NEG_RATIO=2` is implemented but was never run); all other rows. | No reason beyond class balance; Platt scaling undoes the balance afterwards (A). | Specialist B sees only 4,027 of the 13,787 Other rows. Its weak precision (0.85) is the main weakness the OvR report names. Untested. |
| D19 | **Negatives drawn stratified by bug type from every other row**, including the other specialist's class, so specialists share negatives. | Draw only from Other; non-overlapping negatives. | Unavoidable once every type has a specialist (A). | A saw 1,935 B rows as "not mine". The specialists are not trained on separate data. |
| D20 | **Loss = binary cross-entropy on the specialist's own output only.** | Softmax over its own output and the Other output. | A pure detector of one type (A). | The other outputs are not trained, but they still change because the encoder changes. |
| D21 ⚠ | **Early stopping**: specialists on own-class validation AUC, joint on validation macro-F1. | One criterion for all models (e.g. validation loss). | AUC measures detection skill (A). | AUC saturates near 0.999, so specialists keep their epoch 3–9 weights, while the joint model goes up to epoch 19. This different stopping rule partly drives the energy comparison (D48). |

## 7. Training hyperparameters

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D22 ⚠ | **lr 2e-5, batch 32, weight decay 0.01, 10% warm-up, linear decay, at most 20 epochs, patience 5, bf16; the same for every model; no tuning in this project.** | Tuning per model, or tuning the shared setting. | Sibling settings; 20 epochs / patience 5 after models were still improving at 10 / 3 (E, sibling). Similar settings make merging easier (P). | The joint model hit the 20-epoch limit in 2 runs (`2026-10-28_14-01-30_ovr` and seed 43; best epoch 19), so it may be under-trained, which would make the merge gap look smaller. Warm-up and decay are set for 20 epochs, so a model that stops early never reaches a low learning rate. |
| D23 | **Deterministic GPU kernels**; reruns are bit-identical. | – | Reproducibility (P). | The joint model is bit-identical across all designs on the same GPU. A strength. |

## 8. Joint baseline

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D24 | **Joint model**: all training rows, softmax cross-entropy, the same frozen head, no calibration. | A joint model with a trainable head; multi-task training. | The single-model reference; unchanged from `main` (P). | The merges are Platt-calibrated on validation, the joint model is not. If this unequal post-processing favours either side, it favours the merges. |

## 9. Merging

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D25 | **Four methods via mergekit**: weight average, task arithmetic (TA), TIES, DARE-TIES. | RegMean, Fisher merging, ZipIt!, Git Re-Basin, AdaMerging. | Standard methods with a library implementation (P, user request to use libraries). RegMean is listed as open on `main`. | Covers the common family of methods. Methods that use activations or data (RegMean, AdaMerging) are not tested. |
| D26 ⚠ | **Grids**: TA λ 0.1–1.0; TIES density {0.1…1.0} × λ {0.5…2.0}; DARE-TIES density {0.1…0.9} × the same λ; `normalize: true` for both. | Wider λ (2.5, 3); finer grids. | Taken from the pilot (A). | **TIES chose λ = 2.0, the largest value, in all 6 k = 3 runs and in 2 of 4 k = 2 runs; TA chose λ = 1.0, its largest value, in all 3 measured k = 2 runs.** The best settings may lie outside the grids, so the merge gap may be overstated. A wider grid is proposed in the OvR report (§10) but was not run. |
| D27 | **Settings and the headline method chosen on calibrated validation macro-F1** (ties: first in the grid). | Choose on validation loss; a separate selection set. | Never select on test (P). | Clean with respect to test. But Platt is fitted and scored on the same validation rows, which were also used for early stopping, so validation scores are optimistic. Several settings score within 0.002 of the best, so the choice is partly noise. |

## 10. Turning specialist outputs into one prediction

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D28 | **Platt-calibrate each own output on validation**, refitted for every merge. | No calibration; temperature scaling; isotonic regression. | Merging shifts and shrinks the scores; Platt also undoes the 1:1 balance (A). It adds 0.03–0.15 test macro-F1 to every merge (E). | **The merged model needs a labelled validation set that covers every class.** That limits any claim that the specialists can be built and combined without shared labelled data. |
| D29 ⚠ | **p_Other = ∏(1 − p_k); normalise; argmax.** | Predict Other when every p_k < 0.5; take the highest score; a small learned combiner; use head output 2. | "No specialist claims it" (A). Treats the specialists as independent. | Never compared with an alternative rule. The merges fail mostly by not claiming (B → Other 291 rows), which is exactly where this rule acts. |

## 11. Evaluation

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D30 | **Metrics**: accuracy; per-class and macro precision, recall, F1 and one-vs-rest AUC; confusion matrices. Macro-F1 is the headline. Specialists are also scored as binary detectors, including how often they claim other classes' rows. | Weighted F1; MCC. | Standard (P). Headline values are recomputed with scikit-learn (E). | Good coverage. Claim rates make the "everything is mine" failure visible. |
| D31 ⚠ | **95% CIs from a paired percentile bootstrap of test rows** (1,000 resamples, the same seed for every model). | Resample projects instead of rows; McNemar's test; treat seeds as replicates. | Standard, paired (P). | **Rows from one project are not independent, and 77% of test rows are one project (D9), so row-level CIs are too narrow.** CIs leave out training variance (the reports say so). No correction for the many comparisons. |
| D32 | **Checks fixed before the first full run**: G1 (own-class validation AUC ≥ the joint model's − 0.01), G2 (claims ≤ 10% of every other class's rows). | Other thresholds; no gates. | Fixed in advance, a good practice (P). The thresholds themselves are assumptions (A). | G2 fails in every disjoint run (B claims 41–52% of C rows); G1 fails for disjoint B at seed 44. |
| D33 ⚠ | **Ensemble, TF-IDF and majority baselines removed, and G3 dropped** (2026-11-18). The only floor left is untuned CodeBERT with a random head. | Keep the ensemble as the bound for a merge; add routing. | **No reason recorded** (the commit says "user decision"). The earlier literature check called the ensemble "the bound to compare against" (arXiv 2603.03535; Git Re-Basin; ZipIt!). | Before removal the ensemble beat the headline merge (0.922 vs 0.903) and G3 failed for seeds 42 and 44. Dropping a baseline after it beat the method is a reporting-bias risk. Reviewers will likely ask for an ensemble or routing comparison. The untuned floor is trivially weak. |

## 12. Replication and hardware

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D34 | **3 seeds** (42, 43, 44) for the measured runs. | 5 or more seeds. | User decision, 2026-11-03 (U). | n = 3 gives SDs, no p-values. The k = 3 merge spread is large (0.871 / 0.913 / 0.870). |
| D35 | **The paper's numbers come from soarserver-5 (1 × L4)**; the earlier A100 runs stay as earlier results. | Report the A100 numbers. | Bit-identity holds only on the same GPU; energy needs a quiet machine (E). | Consistent within the paper. k = 2 joint: 0.967 on the A100, 0.971 ± 0.006 on the L4. |
| D36 | **Training order rotates with the seed; 60 s pause between stages.** | A fixed order. | Spreads drift in machine temperature and power across models (P, Cruz 2021). | Limits order effects in the energy numbers. |

## 13. Extension to k = 3

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D37 | **C = `CHANGE_NUMERAL`**; Other shrinks to 10 types. | Another type. | User decision, 2026-11-18 (U); the third-largest type. | Same caveat as D6. |
| D38 | **Overlapped setting = main result**: A and B are reused from the k = 2 runs although they saw 1,090 / 972 C rows as "not mine". | Disjoint as the main result. | Class-incremental learning calls overlapped the realistic setting (MiB, PLOP, Rainbow Memory, i-Blurry) (L); "not A" stays a correct label once C is added (Rifkin & Klautau 2004) (L); it is the only setting where reuse is real (A). | A and B rarely claim C (≤ 2.4%), so adding C may look easier than adding a type never seen before. The report says so. |
| D39 | **Disjoint ablation on all 3 seeds**: A and B retrained with their C negatives swapped for other rows; C and the joint model shared with the overlapped run. | Seed 42 only (the rationale report recommended this); no ablation. | Isolates how much the overlap helps (A). User chose 3 seeds. | Clean pairing (the swap is the only difference). Headline Δ disjoint − overlapped: +0.007 / −0.041 / −0.003 (mean −0.012 ± 0.026), so the seeds disagree. |
| D40 | **Disjoint: Platt and claim rates refitted on full validation (C rows included)**; C excluded only from early stopping. | Calibrate without C rows. | C exists by the time of merging (A). | At system level, disjoint A and B still get a little C information (2 Platt parameters, and merge selection on validation with C rows). It is "never trained on C", not "never saw C". |

## 14. Energy measurement

| # | Decision | Alternatives | Rationale (basis) | Impact |
|---|---|---|---|---|
| D41 | **CodeCarbon 3.3.2**, offline, whole-machine mode, location Saskatchewan, PUE 1 (plus one row × 1.56). Blocks use only the task API, back to back. | Hardware power meters; a different tool. | Literature protocol (Strubell 2019, Henderson 2020, Luccioni 2024) (L). Task-only blocks work around a measured CodeCarbon bug (E). | Software measurement is a lower bound (the energy plan names this). |
| D42 | **Measured on soarserver-5**, a quiet machine, launched detached, with check E1 (no foreign processes on our GPU, foreign CPU use ≤ idle + 1 core). | soarserver-1 (shared GPUs, RAPL root-only). | Clean measurement (P, Cruz 2021) (E: E1 passes in all 9 runs). | Credible energy numbers. |
| D43 ⚠ | **Headline = total kWh** (GPU measured; CPU estimated from TDP × load; RAM a constant 54 W estimate), plus GPU kWh alone. | GPU only as the headline. | Total is what Strubell, Henderson, Wang and Luccioni report; GPU-only is what Dodge, BLOOM and ML.ENERGY report (L). User decision. | About 54% of training energy is estimated, near-constant power, so total-kWh ratios are largely wall-time ratios. Only the GPU column is measured. The ratios agree (0.84 total vs 0.82 GPU), so the conclusion holds either way. |
| D44 | **Route definitions**: merge route = both specialists + the whole merge stage (all 4 grids, 77 merges + checks); "headline method only" as a lower bound; joint route = one training. Adding a class = Specialist C + 3-way merge. | Count only the chosen method; include evaluation. | All grids are needed because the method is chosen on validation (A). | Fair to the joint model. Neither route includes training-hyperparameter search (none was done). "Add a class" leaves out A and B as sunk cost; the whole k = 3 route is 1.60× the 4-class joint model. |
| D45 | **Inference benchmark**: validation rows, seed-42 run only, ≥ 60 s per block × 10 shuffled repetitions, idle blocks for the baseline. | Test rows; every seed. | Keeps test rows untouched; NVML is coarse on short blocks (Yang et al.) (L). | Merged and joint models have the same architecture, so equal energy per prediction is expected. E3 is a sanity check, not a finding. |
| D46 | **Carbon**: CodeCarbon's Saskatchewan intensity (654.9 g/kWh) plus fixed world, Canada and Saskatchewan values; embodied emissions excluded. | Market-based intensity; include embodied emissions. | User decision, 2026-11-05 (A). | Named as a limitation in the plan. |
| D47 | **Energy is measured on 3 seeds, with the same split.** | More seeds. | User decision (U). | The joint route's energy varies a lot (0.090 / 0.128 / 0.115 kWh), because of early stopping. |
| D48 ⚠ | (A consequence, not a separate choice:) **the energy ratio depends on where early stopping lands.** | Fixed epoch budgets as a sensitivity check. | Not addressed. | Per-seed merge/joint ratios are 1.01 / 0.66 / 0.84. The joint model trained 14–20 epochs (k = 2) but 10–12 epochs (4-class), which is why the "add a class" projection (0.057 vs 0.111 kWh) overestimated both measured values (0.042 vs 0.068). Different stopping metrics (D21) feed straight into the energy result. |

## 15. Reproducibility engineering (routine, listed once)

A non-smoke run refuses to start with uncommitted code, and every run records its git commit, versions and hardware (`machine.json`). All 114 package versions are pinned. Runs avoid the Kerberos home directory. Stages log their energy, wall time and process ID, so a resumed stage is never counted twice. Specialists A and B are reused through checked adoption (D16). These support the reproducibility claims and need no further justification.

---

## 16. Open issues

Ordered by how much they could change a conclusion. "Action" is a suggestion, not a decision.

| Priority | Issue | Decisions | Why it matters | Possible action |
|---|---|---|---|---|
| **High** | Test set is 76.8% one project (`android.platform_frameworks_base`) | D9, D31 | The headline numbers mostly describe one codebase; row-level CIs are too narrow. No report mentions it. | Report it. Add scores without that project, per-project results, and a bootstrap that resamples projects. Or evaluate on more folds. |
| **High** | TIES and TA settings at the edge of the grid | D26 | The merge gap (−0.06 to −0.10) may be partly a grid artifact. | Extend λ to 2.5–4 (TIES) and 1.0–1.5 (TA), still chosen on validation. |
| **High** | Ensemble baseline removed without a recorded reason, after it beat the merge | D33 | Looks like dropping an unfavourable comparison; the literature check named it as the bound. | Record the reason, or report the ensemble numbers already in the 2026-11-05 runs. |
| **High** | The edit input makes the task close to rule-decidable | D7, D6 | The method is tested on an easy, rule-like task; a ceiling near 0.97 hides differences. | Describe the task as "bug-type classification of a known fix". Consider a rule baseline, or one `INPUT=buggy` run. |
| Medium | Different early-stopping metrics for specialists and joint model | D21, D48 | Mixes up the accuracy and energy comparisons. | Sensitivity check: the same metric, or fixed epochs for all models. |
| Medium | Joint model hit the 20-epoch limit in 2 runs | D22 | The joint reference may be under-trained. | Raise the limit for the joint model in one run. |
| Medium | Negative ratio 1:1 never varied | D18 | Specialist B's weak precision may be a sampling choice, not a limit of the method. | Run `NEG_RATIO=2` (already implemented). |
| Medium | One small, concentrated validation set used for every choice | D10, D27 | Selection noise and over-fitting to 46 projects. | Report how flat the grids are; consider a separate calibration split. |
| Medium | The merge needs labelled validation data for all classes | D28 | Limits the claim that specialists can be built independently. | State it as a requirement of the method. |
| Medium | Combination rule never compared with an alternative | D29 | The main error (A and B rows sent to Other) sits in this rule. | Compare with a threshold rule or a small learned combiner on validation. |
| Medium | No recorded reason for picking A, B and C | D6, D37 | Selection could be read as favourable. | Record the reason (e.g. largest types). Note that results for small types are untested. |
| Low | Disjoint specialists still use C rows in Platt scaling and merge selection | D40 | The ablation is slightly less strict than its name suggests. | State it in the method section. |
| Low | Test fold 0 chosen without a recorded reason | D9 | Cannot rule out a fold effect. | State that it is the default; see the first high-priority row. |
| Low | Warm-up and decay set for 20 epochs | D22 | Early-stopped models never decay the learning rate fully. | Mention it; it applies to every model alike. |
| Low | Total kWh is mostly estimated power | D43 | The ratios are close to time ratios. | Lead with the GPU-only ratio, or report both equally (they agree). |

## 17. Decisions well supported (for the methodology section)

- **"Not mine" rows** (D17): literature (FedAwS, FedOV) plus direct evidence (sibling step 9: 100% claims without them).
- **Frozen shared head** (D15): measured to cost nothing (sibling G4e).
- **Grouping by project and handling mirrors** (D2, D9, D10): no project in two splits (asserted in code).
- **Test isolation** (D12) and **selection on validation only** (D27).
- **Overlapped vs disjoint at k = 3** (D38, D39): grounded in the class-incremental learning literature, with a paired ablation on 3 seeds.
- **Energy protocol** (D41–D45): follows published practice, with checks E1–E3 that pass in every measured run.
- **Determinism and traceability** (D23, §15): bit-identical reruns; every result tied to a commit.
