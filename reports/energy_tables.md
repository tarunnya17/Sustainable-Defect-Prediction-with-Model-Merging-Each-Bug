# Energy: 3 run(s), seeds 42, 43, 44

## 1 Setup

|            | value                                                                                                                              |
|:-----------|:-----------------------------------------------------------------------------------------------------------------------------------|
| Host       | soarserver-5                                                                                                                       |
| GPU        | NVIDIA L4, 23,034 MiB, power limit 72 W, driver 595.84                                                                             |
| CPU        | INTEL(R) XEON(R) SILVER 4510, 48 threads                                                                                           |
| RAM        | 755.6 GiB                                                                                                                          |
| OS         | Linux-6.8.0-136-generic-x86_64-with-glibc2.39                                                                                      |
| Software   | python 3.11.16, torch 2.14.0+cu126, cuda 12.6, transformers 5.20.2, mergekit 0.1.5, scikit-learn 1.9.1, datasets 5.1.0             |
| CodeCarbon | 3.3.2, whole machine (tracking_mode machine)                                                                                       |
| GPU energy | measured (NVML energy counter)                                                                                                     |
| CPU energy | estimated (cpu_load): TDP 300.0 W x (0.1 + 0.9 x load^3)                                                                           |
| RAM energy | estimated from the number of memory modules: 54.0 W                                                                                |
| Location   | CAN / saskatchewan, 654.9 g CO₂e/kWh (CodeCarbon)                                                                                  |
| PUE        | 1 (IT energy only); × 1.56 in table 6                                                                                              |
| Idle power | 42: 100.3 W (GPU 16.3, CPU 30.0, RAM 54.0); 43: 100.9 W (GPU 16.9, CPU 30.0, RAM 54.0); 44: 100.6 W (GPU 16.6, CPU 30.0, RAM 54.0) |
| Code       | 42: 1aa927628a; 43: 1aa927628a; 44: 1aa927628a                                                                                     |

## 2 Stages (mean ± SD over the runs)

`check` is the 5-minute idle baseline; `evaluate` (test scores) is not part of any route.

| stage    | minutes    | GPU kWh         | CPU kWh         | RAM kWh         | total kWh       | mean GPU W   | training FLOPs      |
|:---------|:-----------|:----------------|:----------------|:----------------|:----------------|:-------------|:--------------------|
| check    | 5.0 ± 0.0  | 0.0014 ± 0.0000 | 0.0025 ± 0.0000 | 0.0045 ± 0.0000 | 0.0084 ± 0.0000 | 16.6 ± 0.3   | –                   |
| spec_a   | 13.8 ± 2.1 | 0.0163 ± 0.0025 | 0.0069 ± 0.0011 | 0.0124 ± 0.0019 | 0.0355 ± 0.0055 | 70.9 ± 0.0   | 1.593e+16 ± 2.5e+15 |
| spec_b   | 12.1 ± 1.3 | 0.0142 ± 0.0015 | 0.0060 ± 0.0006 | 0.0109 ± 0.0011 | 0.0311 ± 0.0033 | 70.8 ± 0.1   | 1.389e+16 ± 1.5e+15 |
| joint    | 42.9 ± 7.6 | 0.0509 ± 0.0090 | 0.0214 ± 0.0038 | 0.0386 ± 0.0068 | 0.1109 ± 0.0196 | 71.2 ± 0.0   | 5.201e+16 ± 9.2e+15 |
| merge    | 9.8 ± 0.0  | 0.0102 ± 0.0000 | 0.0050 ± 0.0000 | 0.0088 ± 0.0000 | 0.0241 ± 0.0001 | 62.4 ± 0.0   | –                   |
| evaluate | 7.0 ± 0.0  | 0.0048 ± 0.0000 | 0.0047 ± 0.0000 | 0.0063 ± 0.0000 | 0.0158 ± 0.0001 | 41.1 ± 0.0   | –                   |

<details><summary>Total kWh per stage and run</summary>

| run                         | seed   | check   | spec_a   | spec_b   | joint   | merge   | evaluate   |
|:----------------------------|:-------|:--------|:---------|:---------|:--------|:--------|:-----------|
| 2026-11-05_04-24-19_ovr     | 42     | 0.0084  | 0.0324   | 0.0344   | 0.0896  | 0.0241  | 0.0158     |
| 2026-11-05_06-46-59_ovr_s43 | 43     | 0.0084  | 0.0324   | 0.0279   | 0.1281  | 0.0241  | 0.0156     |
| 2026-11-05_08-28-23_ovr_s44 | 44     | 0.0084  | 0.0419   | 0.0310   | 0.1151  | 0.0240  | 0.0158     |

</details>

## 3 Routes: energy to obtain each 3-class model

Headline merge per run: 42: merged_ties, 43: merged_ties, 44: merged_ties. Total = GPU (measured) + CPU and RAM (estimated); GPU only = the measured part, a lower bound. With 3 runs there are no p-values; the per-run ratios show the spread.

| route                                                   | total kWh       | total kWh per run      | total ratio to joint per run   | mean total ratio   | GPU kWh (measured)   | mean GPU ratio   | hours       | test macro-F1   |
|:--------------------------------------------------------|:----------------|:-----------------------|:-------------------------------|:-------------------|:---------------------|:-----------------|:------------|:----------------|
| Joint model                                             | 0.1109 ± 0.0196 | 0.0896, 0.1281, 0.1151 | 1.00, 1.00, 1.00               | 1.00               | 0.0509 ± 0.0090      | 1.00             | 0.71 ± 0.13 | 0.9709 ± 0.0065 |
| Specialists + merge (all 4 methods' grids)              | 0.0907 ± 0.0063 | 0.0909, 0.0844, 0.0969 | 1.01, 0.66, 0.84               | 0.84               | 0.0407 ± 0.0029      | 0.82             | 0.59 ± 0.04 | 0.9028 ± 0.0107 |
| Specialists + merge (headline method only, lower bound) | 0.0783 ± 0.0063 | 0.0785, 0.0719, 0.0845 | 0.88, 0.56, 0.73               | 0.72               | 0.0354 ± 0.0029      | 0.71             | 0.51 ± 0.04 | 0.9028 ± 0.0107 |
| Specialists, run as an ensemble                         | 0.0667 ± 0.0063 | 0.0668, 0.0603, 0.0729 | 0.75, 0.47, 0.63               | 0.62               | 0.0305 ± 0.0029      | 0.62             | 0.43 ± 0.04 | 0.9217 ± 0.0103 |

## 4 Inference (run 2026-11-05_04-24-19_ovr; idle power from 10 idle blocks: 114.7 W)

Validation rows, predicted the way evaluate.py does. "Minus idle" subtracts the idle power over the block's duration.

| configuration       | repetitions   | predictions per repetition   | seconds    | J per 1,000 predictions   | J per 1,000, minus idle   | GPU J per 1,000 (measured)   | mean GPU W   |
|:--------------------|:--------------|:-----------------------------|:-----------|:--------------------------|:--------------------------|:-----------------------------|:-------------|
| Joint model         | 10            | 31,218                       | 59.9 ± 0.4 | 294.9 ± 2.2               | 74.9 ± 0.7                | 133.7 ± 1.1                  | 69.7 ± 0.1   |
| Headline merge      | 10            | 34,056                       | 65.2 ± 0.3 | 294.4 ± 1.5               | 74.7 ± 0.4                | 133.5 ± 0.7                  | 69.7 ± 0.1   |
| Ensemble (2 passes) | 10            | 17,028                       | 65.5 ± 0.3 | 590.8 ± 3.0               | 150.0 ± 0.9               | 267.9 ± 1.5                  | 69.7 ± 0.1   |
| TF-IDF (CPU)        | 10            | 227,040                      | 58.4 ± 0.6 | 29.4 ± 0.4                | -0.1 ± 0.2                | 7.8 ± 0.2                    | 30.4 ± 0.6   |

Pairs (Mann-Whitney U and Cliff's δ on total J per 1,000 predictions; δ > 0: the second uses more):

| pair                                  | ratio of means, total   | ratio of means, GPU only   | Mann-Whitney U   | p       | Cliff's δ   |
|:--------------------------------------|:------------------------|:---------------------------|:-----------------|:--------|:------------|
| Joint model vs Headline merge         | 0.998                   | 0.998                      | 63               | 0.34    | +0.26       |
| Joint model vs Ensemble (2 passes)    | 2.004                   | 2.004                      | 0                | 0.00018 | -1.00       |
| Headline merge vs Ensemble (2 passes) | 2.007                   | 2.007                      | 0                | 0.00018 | -1.00       |
| Joint model vs TF-IDF (CPU)           | 0.100                   | 0.059                      | 100              | 0.00018 | +1.00       |

Break-even (mean route energies of table 3, energy per prediction of this table):

| comparison                    | after this many predictions the second is cheaper (total energy)   | the same with GPU energy only   |
|:------------------------------|:-------------------------------------------------------------------|:--------------------------------|
| Ensemble route vs merge route | 292,164 predictions                                                | 273,576 predictions             |
| Ensemble route vs joint route | 538,425 predictions                                                | 546,885 predictions             |

## 5 Adding a class (projection, not measured)

Assumes a third specialist costs the mean of A and B, the merge stage costs the same for k = 3, and a 4-class joint model costs what the 3-class one does. Measured once the k = 3 design exists.

| route                                   | total kWh       | GPU kWh         |
|:----------------------------------------|:----------------|:----------------|
| Train one more specialist + merge again | 0.0574 ± 0.0031 | 0.0255 ± 0.0014 |
| Retrain the joint model                 | 0.1109 ± 0.0196 | 0.0509 ± 0.0090 |

## 6 CO₂e per route (g CO₂e, mean kWh × intensity × PUE)

| carbon intensity                       | Joint model   | Specialists + merge (all 4 methods' grids)   | Specialists + merge (headline method only, lower bound)   | Specialists, run as an ensemble   |
|:---------------------------------------|:--------------|:---------------------------------------------|:----------------------------------------------------------|:----------------------------------|
| CodeCarbon, saskatchewan (654.9 g/kWh) | 72.6          | 59.4                                         | 51.3                                                      | 43.7                              |
| World average (475 g/kWh)              | 52.7          | 43.1                                         | 37.2                                                      | 31.7                              |
| Canada (170 g/kWh)                     | 18.9          | 15.4                                         | 13.3                                                      | 11.3                              |
| Saskatchewan (660 g/kWh)               | 73.2          | 59.9                                         | 51.7                                                      | 44.0                              |
| CodeCarbon's value × PUE 1.56          | 113.3         | 92.7                                         | 80.0                                                      | 68.1                              |

## Checks E1 (clean measurement) and E2 (blocks cover the stages)

| run                         | E1 clean   | blocks with foreign GPU processes   | idle foreign CPU cores   | blocks with foreign CPU > idle + 1 core   | CodeCarbon GPU warnings   | E2 coverage   | lowest coverage   |
|:----------------------------|:-----------|:------------------------------------|:-------------------------|:------------------------------------------|:--------------------------|:--------------|:------------------|
| 2026-11-05_04-24-19_ovr     | pass       | –                                   | 0.04                     | –                                         | 0                         | pass          | 0.979 (check)     |
| 2026-11-05_06-46-59_ovr_s43 | pass       | –                                   | 0.03                     | –                                         | 0                         | pass          | 0.980 (check)     |
| 2026-11-05_08-28-23_ovr_s44 | pass       | –                                   | 0.02                     | –                                         | 0                         | pass          | 0.982 (check)     |

**E3** (merge vs joint per prediction within 5%: 0.2%; ensemble / joint in [1.7, 2.3]: 2.00) → **pass**.

