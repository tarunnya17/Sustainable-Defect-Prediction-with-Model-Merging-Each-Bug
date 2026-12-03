# Adding a class: overlapped or disjoint setting?

Written 2026-11-18, before planning the k = 3 runs (a third specialist, class C = `CHANGE_NUMERAL`).

Numbers in square brackets, such as [2], point to the reference list in §5. That list also says what each paper claims and where this report uses it.

## 1. The question

To measure "adding a class" for real, the plan keeps Specialists A and B from the measured k = 2 runs and trains only a new Specialist C. Then it merges the three.

But A and B already saw C rows during their training, as "not mine" rows:

| specialist | "not mine" rows | of which C rows | share of the "not mine" rows | share of all C training rows |
|---|---|---|---|---|
| A | 6,448 | 1,090 | 16.9% | 32.8% |
| B | 5,910 | 972 | 16.4% | 29.2% |

The counts are the same for seeds 42, 43 and 44: the draw (`common.ovr_rows`) is stratified by bug type, so a seed changes only which rows are picked.

So when C is "added", A and B have already learned "C is not mine". Is that a valid setup?

## 2. The two settings in the literature

Class-incremental learning studies exactly this case: classes are learned in steps, and a later step adds new classes. The papers name two settings by **whether future classes may appear in the data of earlier steps** [1, 2].

### Disjoint

- **Rule:** the data of step t holds only old and current classes. Future classes never appear in it. This is the setting of the earlier work [3] that MiB [1] builds on.
- **Logic:** a clean lab setting. The new class is completely new to the old models, so the step tests only how well the new class is added.
- **Criticism:** someone must remove every future-class example in advance, and that needs knowing the future.
  - PLOP [2]: "in a real setting there isn't any oracle method to exclude future classes from the background."
  - Rainbow Memory [4] calls disjoint class splits "less realistic rather artificial".
  - i-Blurry [5] calls them "not plausible".

### Overlapped (in continual classification: "blurry")

- **Rule:** the data of step t may also contain future classes. Before a class has its own label, its examples sit inside the background (here: "not mine" / Other) [1, 2]. The classification papers call the same idea "blurry" [4, 5].
- **Logic:** this is how data really arrives. A new category is usually examples that were already there and are now given their own name.
- **Status:** PLOP [2] calls it "the most challenging and realistic" setting and uses it for its main results. MiB [1] also reports it.

### The known problem in overlapped: background shift

In segmentation, a future-class pixel is labelled **background** at the earlier step. Once that class is added, the label is wrong: the old model has learned "this is background", while the new step says "this is class C".

MiB [1] names this the semantic shift of the background: pixels "associated to the background during a learning step may be assigned to a specific object class in subsequent steps." Its method is mostly a fix for that.

## 3. Where this project stands

**This project is the overlapped setting** (in the sense of [1, 2]). A and B were trained while C rows were in the pool, unlabelled as C.

The background-shift problem [1] does **not** hit the specialists:

- **A's label for a C row was "not A", and that stays true after C is added.** In MiB [1] the label was "background", which becomes false. This is the normal one-vs-rest rule: each binary classifier treats every other class as negative [6].
- **The specialists never learn "Other".** The merged model computes it as p_Other = ∏(1 − p_k) (`common.combine_ovr`), so adding C simply adds one more factor.
- **The only model that learned "C is Other" is the k = 2 joint model.** The k = 3 plan retrains the joint model anyway, because that is the route being compared.

No test rows are involved: C's test rows were never used by any model. Only validation rows were used, for early stopping and Platt calibration, as before.

**The real caveat** is a possible *advantage*, not an error. Because A and B have already seen about 1,000 C rows each as "not mine", they should rarely claim C. So adding C may look easier than adding a truly unseen bug type. In the disjoint setting A and B would never have seen C, and they could claim more C rows.

How large this effect is can only be measured by running the disjoint version.

## 4. Which setting fits this research

**Main result: overlapped.** Reasons:

1. **It matches how a new bug class appears in practice.**
   - ManySStuBs4J's types are patterns matched on mined fix commits [7], so a "new class" is a new pattern defined over commits that already exist.
   - Those bugs were in the history all along, as "Other".
   - A team cannot remove future types from its old training data, because it does not know them yet. That is PLOP's "no oracle" argument [2].
2. **It is the setting the field calls realistic.** PLOP [2], Rainbow Memory [4] and i-Blurry [5] all say so.
3. **It is the only setting where reuse is real.** The point of the energy question is that A and B are *not* retrained. In disjoint, A and B would first have to be retrained without C, so the measured k = 2 models could not be reused.
4. **Its labels are correct here,** so the main criticism of overlapped, background shift [1], does not apply (§3).

**Plus a disjoint check as an ablation (recommended: seed 42).**

- **How:** retrain A and B without C rows: their usual "not mine" rows with each C row swapped for an unused row of another type (same count; every other row unchanged, so the swap is the only difference), and no C rows in the validation rows used for early stopping. Then add C and merge as in the main run. Specialist C and the 4-class joint model are shared with the overlapped run of the same seed.
- **What it shows:** how much of the merge's k = 3 score comes from A and B having already seen C.
  - If the two settings are close, the result does not depend on the overlap.
  - If disjoint is clearly worse, the paper reports both numbers and says the add-a-class result holds for re-labelled existing types, not for never-seen ones.
- **Cost:** two specialist trainings, one merge and one evaluation (about 1 h on the L4).
- It is an accuracy check only. Its energy is not part of the add-a-class route, because A and B are retrained.

**What the write-up should say:**
- the setting's name ("overlapped", after MiB [1] / PLOP [2]);
- the C counts in the table in §1;
- why the labels stay correct (§3);
- the disjoint result as the bound on the overlap's effect.

## 5. References

**[1]** Cermelli, Mancini, Rota Bulò, Ricci, Caputo. *Modeling the Background for Incremental Learning in Semantic Segmentation* (MiB). CVPR 2020. arXiv:2002.00718.
- **Claims:** in incremental segmentation, pixels labelled background at one step may belong to a class added later ("semantic shift of the background"); its method is mostly a fix for that. It reports results in both the disjoint and the overlapped setting.
- **Used in:** §2 (names of the settings, overlapped results, background shift), §3 (why the shift does not hit one-vs-rest specialists), §4 (the setting's name).

**[2]** Douillard, Chen, Dapogny, Cord. *PLOP: Learning without Forgetting for Continual Semantic Segmentation.* CVPR 2021. arXiv:2011.11390.
- **Claims:** defines the disjoint and overlapped settings; argues that disjoint needs an oracle ("in a real setting there isn't any oracle method to exclude future classes from the background"); calls overlapped "the most challenging and realistic" and uses it for its main results.
- **Used in:** §2 (definitions, criticism of disjoint, status of overlapped), §4 (reasons 1 and 2, the setting's name).

**[3]** Michieli, Zanuttigh. *Incremental Learning Techniques for Semantic Segmentation.* ICCV Workshops 2019.
- **Claims:** the earlier incremental-segmentation setting that MiB builds on, in which novel classes are never present in the images of earlier steps (the disjoint idea).
- **Used in:** §2 (origin of the disjoint setting).

**[4]** Bang, Kim, Yoo, Ha, Choi. *Rainbow Memory: Continual Learning with a Memory of Diverse Samples.* CVPR 2021. arXiv:2103.17230.
- **Claims:** for continual *classification*, studies "blurry" class-incremental learning (tasks share classes, like overlapped) and calls disjoint class splits "less realistic rather artificial".
- **Used in:** §2 (criticism of disjoint, the term "blurry"), §4 (reason 2).

**[5]** Koh, Kim, Ha, Choi. *Online Continual Learning on Class Incremental Blurry Task Configuration with Anytime Inference* (i-Blurry). ICLR 2022. arXiv:2110.10031.
- **Claims:** "the disjoint setup is less realistic" and disjoint splits are "not plausible"; proposes i-Blurry, where new classes keep arriving and tasks overlap.
- **Used in:** §2 (criticism of disjoint, the term "blurry"), §4 (reason 2).

**[6]** Rifkin, Klautau. *In Defense of One-Vs-All Classification.* JMLR 5, 2004.
- **Claims:** one-vs-rest (one-vs-all) with well-tuned binary classifiers is as accurate as more complex multiclass schemes; each binary classifier treats every other class as a negative.
- **Used in:** §3 (why "not A" stays a correct label after C is added).

**[7]** Karampatsis, Sutton. *How Often Do Single-Statement Bugs Occur? The ManySStuBs4J Dataset.* MSR 2020.
- **Claims:** builds ManySStuBs4J by mining bug-fix commits and matching single-statement changes to fixed bug-type patterns.
- **Used in:** §4 (reason 1: a "new class" is a new pattern over commits that already exist).

**Checking status:**
- The PLOP [2], Rainbow Memory [4] and i-Blurry [5] quotes were read in the papers' arXiv HTML.
- MiB's [1] background-shift sentence was read verbatim. Its exact disjoint and overlapped wording was not, so it is cited through PLOP's [2] description.
- Venues are taken from the arXiv comment fields.
