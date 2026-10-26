# Pilot dataset summary

Made by `src/prepare_data.py --test-fold 0` from `/u1/users/scb052/Projects/merge-defect-pred/data/processed_large/all.parquet` (MD5 `28bae37461d7a3325520e60eea3deabd`).

- Rows: **36598**. Labels: 0 = A (`DIFFERENT_METHOD_SAME_ARGS`), 1 = B (`CHANGE_IDENTIFIER`), 2 = Other (11 other types).
- Test = source fold 0. Validation = part 1 of a 10-part StratifiedGroupKFold of the remaining folds (first part with no split group over 5% of the pool; excluded: JetBrains.intellij-community, liferay.liferay-portal).
- No split group appears in more than one split (checked).

## Rows per split and label

| split   |    A |    B |   Other |   rows |
|:--------|-----:|-----:|--------:|-------:|
| train   | 6448 | 5910 |   13787 |  26145 |
| val     |  652 |  655 |    1531 |   2838 |
| test    | 1517 | 1644 |    4454 |   7615 |

## Label shares per split

| split   |     A |     B |   Other |
|:--------|------:|------:|--------:|
| train   | 0.247 | 0.226 |   0.527 |
| val     | 0.23  | 0.231 |   0.539 |
| test    | 0.199 | 0.216 |   0.585 |

## Projects per split

| split   |   projects |   split_groups |
|:--------|-----------:|---------------:|
| train   |        408 |            406 |
| val     |         46 |             46 |
| test    |        148 |            148 |

## Bug types inside Other

| label                          |   train |   val |   test |
|:-------------------------------|--------:|------:|-------:|
| CHANGE_CALLER_IN_FUNCTION_CALL |     929 |    87 |    254 |
| CHANGE_NUMERAL                 |    3328 |   323 |    907 |
| CHANGE_OPERAND                 |     402 |    45 |    178 |
| CHANGE_OPERATOR                |    1265 |   102 |    409 |
| CHANGE_UNARY_OPERATOR          |     633 |    45 |    169 |
| LESS_SPECIFIC_IF               |    1079 |    94 |    387 |
| MORE_SPECIFIC_IF               |    1116 |    89 |    564 |
| OVERLOAD_METHOD_DELETED_ARGS   |     905 |   131 |    258 |
| OVERLOAD_METHOD_MORE_ARGS      |    2827 |   524 |    818 |
| SWAP_ARGUMENTS                 |     384 |    26 |    103 |
| SWAP_BOOLEAN_LITERAL           |     919 |    65 |    407 |
