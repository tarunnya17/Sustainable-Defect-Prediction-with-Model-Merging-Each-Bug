"""Build the pilot dataset: one 3-class label per row and ONE fixed train/val/test split.

Source: the cleaned ManySStuBs4J data of the sibling project merge-defect-pred
(`data/processed_large/all.parquet`: 36,598 bug locations, 13 bug types, deduplicated,
mirror projects joined into `split_group`, 5 folds grouped by split group and stratified
by bug type, made with scikit-learn's StratifiedGroupKFold).

Labels:   DIFFERENT_METHOD_SAME_ARGS -> 0 (A),  CHANGE_IDENTIFIER -> 1 (B),  the other 11 types -> 2 (Other)

Split (every later script reads only the `split` column, so all models share it):
  test   fold --test-fold (default 0) of the source folds. Only evaluate.py reads it.
  val    from the other folds: scikit-learn StratifiedGroupKFold(10 splits, shuffle, seed 42) by
         split group, stratified by y; the first of the 10 parts that holds no split group
         bigger than 5% of the pool (so one huge project can't dominate early stopping).
  train  the rest of the other folds.

Writes data/pilot.parquet, data/SOURCE.md and reports/data_summary.md.

Usage:  .venv/bin/python src/prepare_data.py [--test-fold 0]
"""
import argparse
import hashlib

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASS_A, CLASS_B, CLASSES, DATA, LOC, ROOT, SEED, SOURCE

VAL_PARTS = 10
VAL_MAX_GROUP = 0.05


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-fold", type=int, default=0, choices=range(5))
    args = ap.parse_args()

    df = pd.read_parquet(SOURCE)
    df["y"] = df.label.map({CLASS_A: 0, CLASS_B: 1}).fillna(2).astype(int)
    df["split"] = "train"
    df.loc[df.fold == args.test_fold, "split"] = "test"

    pool = df[df.split == "train"]
    sizes = pool.split_group.value_counts()
    big = set(sizes[sizes > VAL_MAX_GROUP * len(pool)].index)
    sgkf = StratifiedGroupKFold(n_splits=VAL_PARTS, shuffle=True, random_state=SEED)
    for part, (_, idx) in enumerate(sgkf.split(pool, pool.y, groups=pool.split_group)):
        if not set(pool.split_group.iloc[idx]) & big:
            df.loc[pool.index[idx], "split"] = "val"
            break

    # Checks: no project on two sides of a split, labels as expected.
    assert (df.groupby("split_group").split.nunique() == 1).all(), "a split group is in two splits"
    assert (df.y == 0).sum() == (df.label == CLASS_A).sum() and (df.y == 1).sum() == (df.label == CLASS_B).sum()
    assert set(df[df.split == "test"].fold) == {args.test_fold}

    cols = LOC + ["split_group", "label", "y", "text", "text_edit", "split"]
    DATA.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_parquet(DATA, index=False)
    md5 = hashlib.md5(SOURCE.read_bytes()).hexdigest()
    (DATA.parent / "SOURCE.md").write_text(
        f"# Source of data/pilot.parquet\n\n- File: `{SOURCE}`\n- MD5: `{md5}`\n"
        f"- Made by: `src/prepare_data.py --test-fold {args.test_fold}`\n")

    # Summary report --------------------------------------------------------------
    order = ["train", "val", "test"]
    counts = pd.crosstab(df.split, df.y).reindex(order).rename(columns=dict(enumerate(CLASSES)))
    counts["rows"] = counts.sum(axis=1)
    shares = counts[CLASSES].div(counts.rows, axis=0).round(3)
    projects = df.groupby("split").agg(projects=("projectName", "nunique"),
                                       split_groups=("split_group", "nunique")).reindex(order)
    other = df[df.y == 2].groupby(["split", "label"]).size().unstack(0).reindex(columns=order).fillna(0).astype(int)
    lines = ["# Pilot dataset summary", "",
             f"Made by `src/prepare_data.py --test-fold {args.test_fold}` from `{SOURCE}` (MD5 `{md5}`).", "",
             f"- Rows: **{len(df)}**. Labels: 0 = A (`{CLASS_A}`), 1 = B (`{CLASS_B}`), 2 = Other (11 other types).",
             f"- Test = source fold {args.test_fold}. Validation = part {part} of a {VAL_PARTS}-part "
             f"StratifiedGroupKFold of the remaining folds (first part with no split group over "
             f"{VAL_MAX_GROUP:.0%} of the pool; excluded: {', '.join(sorted(big)) or 'none'}).",
             "- No split group appears in more than one split (checked).", "",
             "## Rows per split and label", "", counts.to_markdown(), "",
             "## Label shares per split", "", shares.to_markdown(), "",
             "## Projects per split", "", projects.to_markdown(), "",
             "## Bug types inside Other", "", other.to_markdown(), ""]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "data_summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:7]))
    print(counts.to_string())


if __name__ == "__main__":
    main()
