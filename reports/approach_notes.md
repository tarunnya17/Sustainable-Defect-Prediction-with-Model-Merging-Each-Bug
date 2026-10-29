# Notes: the two approaches

**Question:** can two CodeBERT specialists, each trained for its own bug type, be merged (by weight arithmetic) into one model that classifies the defect, and how close does it get to a jointly trained model?

**Shared setup (both approaches)**
- Data: ManySStuBs4J, cleaned. 3 classes: A = `DIFFERENT_METHOD_SAME_ARGS`, B = `CHANGE_IDENTIFIER`, Other = the 11 remaining types.
- Same model: CodeBERT with one frozen 3-output head. Only the encoder trains, so a merged encoder still fits that head.
- Same split: a fixed test set, a validation set taken from the rest, seed 42. The test set is used only for the final scores.
- Same baseline: a **joint model** trained on all rows with 3-class cross-entropy. It is identical in both approaches.
- Same merge methods (mergekit): average, task arithmetic (TA), TIES, DARE-TIES. Settings (e.g. λ, density) are chosen on validation, never on test.
- **Headline merge** = the merged model with the best validation macro-F1. Its test score is reported as "the merge's result", so we never pick a merge by looking at test.
- **Ensemble** = both specialists run separately and their outputs combined. It is the best a merge could plausibly do.

---

## Approach 1: label-skewed specialists (branch `main`)

**Idea:** each specialist still solves the full 3-class task, but sees mostly its own type.

```
 training data (all 3 classes)
        |
        +--> Specialist A: key share 50/80/95% of its rows are A, rest mixed
        +--> Specialist B: same, with B as the key class
        +--> Joint model : all rows, balanced view
                |
   A-encoder + B-encoder --merge (avg / TA / TIES / DARE-TIES)--> one encoder
                |
        frozen 3-class head --> argmax --> predicted class
```

**Steps and why**
1. *Skew the training data* (key share 50 / 80 / 95%). It makes each specialist "know" one type better. Varying the share shows how specialisation hurts or helps the merge.
2. *Train each specialist with normal 3-class loss, early stopping on validation.* Simple, and the outputs already match the final task.
3. *Merge the encoders.* The merged model needs no extra routing or retraining.
4. *Compare on the same test rows* with the joint model and an ensemble (running both specialists and combining them), which is the upper bound for a merge.

**Results (test macro-F1)**

| Key share | Headline merge | vs joint |
|---|---|---|
| 50% | 0.968 (DARE-TIES) | +0.001 |
| 80% | 0.953 (TIES) | −0.014 |
| 95% | 0.927 (TIES) | −0.040 |

Joint = 0.967. The more skewed the data, the worse the merge.
The loss is mostly B → Other.

---

## Approach 2: one-vs-rest specialists (this branch, `method/per-class-specialist`)

**Idea:** each specialist learns only one yes/no question: "is this bug my type?" The merged model answers both questions at once.

```
 Specialist A: A rows ("mine") + equal number of other rows ("not mine")
   -> trained on output 0 only, binary cross-entropy
 Specialist B: B rows + equal number of other rows
   -> trained on output 1 only
                |
   A-encoder + B-encoder --merge--> one encoder
                |
   one forward pass gives p_A (output 0), p_B (output 1)
                |
   Platt-calibrate each on validation
                |
   p_Other = (1 - p_A)(1 - p_B)  -> normalise -> argmax -> A / B / Other
```

**Steps and why**
1. *Each specialist gets "mine" + "not mine" rows.* With only own-class rows a specialist learns "everything is mine" (seen in an earlier experiment: merged 0.43 vs joint 0.97). The "not mine" rows fix that. Their real types are never used.
2. *Binary loss on the specialist's own output only.* The specialist is a pure detector for its type. Output 2 (Other) is never trained by specialists.
3. *Early stopping on own-class validation AUC.* It measures the detection skill we care about.
4. *Merge encoders.* Same tools as approach 1.
5. *Platt calibration, then p_Other = (1 − p_A)(1 − p_B).* The outputs of different models and merges are on different scales, so calibration makes them comparable. "Other" is simply "neither A nor B".

**Results (test macro-F1)**

| Model | Macro-F1 |
|---|---|
| Joint | 0.967 |
| Ensemble (both specialists, same rule) | 0.930 |
| Merge: DARE-TIES / TIES / TA / average | 0.916 / 0.909 / 0.908 / 0.814 |

- Each specialist is a good detector of its own type (own-class AUC 0.999 for A, 0.991 for B) and rarely claims other types' rows (at most 4.6%).
- The headline merge (TIES) is 0.020 below the ensemble [−0.028, −0.014].
- Merges lose by *not claiming* (B → Other 291, A → Other 92). The ensemble loses by *over-claiming* (Other → B 219).
- The two task vectors are nearly orthogonal (cos 0.07), so merging mixes unrelated directions.

---

## Side by side

| | Label-skewed | One-vs-rest |
|---|---|---|
| Specialist task | 3-class, skewed data | binary: mine vs not mine |
| Loss | 3-class cross-entropy | BCE on own output only |
| Early stopping | validation macro-F1 | own-class validation AUC |
| Output rule | argmax of the 3 logits | calibrate, combine, argmax |
| Best merge vs joint | −0.040 to +0.001 | −0.058 |
| Best merge vs ensemble | +0.003 to −0.013 | −0.020 |

