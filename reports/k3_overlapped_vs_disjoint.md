# k = 3: disjoint vs overlapped (same seed, same test rows)

Pairs: seed 42: `runs/2026-11-18_17-42-00_ovr_k3_dis` (disjoint) vs `runs/2026-11-18_14-05-01_ovr_k3` (overlapped); seed 43: `runs/2026-11-18_18-37-41_ovr_k3_dis_s43` (disjoint) vs `runs/2026-11-18_15-38-21_ovr_k3_s43` (overlapped); seed 44: `runs/2026-11-18_19-30-45_ovr_k3_dis_s44` (disjoint) vs `runs/2026-11-18_16-42-20_ovr_k3_s44` (overlapped).

Checked for every pair: the same 7615 test rows; Specialist C and the joint model identical; disjoint Specialists A and B saw 0 C rows, overlapped ones saw A 1,090 / B 972 C training rows.

## 1. Test macro-F1 [95% CI] and the paired difference

The joint model is the same model in both settings, so its Δ is 0 by construction.

| seed   | model                        | overlapped              | disjoint                | Δ disjoint − overlapped [95% CI]   |
|:-------|:-----------------------------|:------------------------|:------------------------|:-----------------------------------|
| 42     | Joint (4 classes)            | 0.9657 [0.9613, 0.9694] | 0.9657 [0.9613, 0.9694] | +0.0000 [+0.000, +0.000]           |
| 42     | Headline merge (TIES / TIES) | 0.8711 [0.8636, 0.8789] | 0.8786 [0.8708, 0.8857] | +0.0074 [-0.001, +0.015]           |
| 42     | Merged: weight average       | 0.7802 [0.7709, 0.7888] | 0.7598 [0.7497, 0.7694] | -0.0204 [-0.029, -0.012]           |
| 42     | Merged: task arithmetic      | 0.8728 [0.8652, 0.8798] | 0.8731 [0.8658, 0.8806] | +0.0002 [-0.007, +0.008]           |
| 42     | Merged: TIES                 | 0.8711 [0.8636, 0.8789] | 0.8786 [0.8708, 0.8857] | +0.0074 [-0.001, +0.015]           |
| 42     | Merged: DARE-TIES            | 0.8651 [0.8571, 0.8728] | 0.8767 [0.8688, 0.8845] | +0.0116 [+0.004, +0.020]           |
| 43     | Joint (4 classes)            | 0.9714 [0.9675, 0.9751] | 0.9714 [0.9675, 0.9751] | +0.0000 [+0.000, +0.000]           |
| 43     | Headline merge (TIES / TIES) | 0.9129 [0.9063, 0.9191] | 0.8717 [0.8637, 0.879]  | -0.0411 [-0.049, -0.034]           |
| 43     | Merged: weight average       | 0.7500 [0.7395, 0.7606] | 0.7160 [0.7048, 0.7268] | -0.0340 [-0.045, -0.023]           |
| 43     | Merged: task arithmetic      | 0.8806 [0.8734, 0.8876] | 0.8241 [0.8149, 0.833]  | -0.0565 [-0.065, -0.048]           |
| 43     | Merged: TIES                 | 0.9129 [0.9063, 0.9191] | 0.8717 [0.8637, 0.879]  | -0.0411 [-0.049, -0.034]           |
| 43     | Merged: DARE-TIES            | 0.8930 [0.886, 0.8996]  | 0.8233 [0.8142, 0.8317] | -0.0698 [-0.078, -0.062]           |
| 44     | Joint (4 classes)            | 0.9666 [0.9629, 0.9705] | 0.9666 [0.9629, 0.9705] | +0.0000 [+0.000, +0.000]           |
| 44     | Headline merge (TIES / TIES) | 0.8697 [0.862, 0.8767]  | 0.8670 [0.8592, 0.8745] | -0.0027 [-0.010, +0.005]           |
| 44     | Merged: weight average       | 0.7507 [0.7412, 0.7604] | 0.7136 [0.7016, 0.7236] | -0.0371 [-0.046, -0.029]           |
| 44     | Merged: task arithmetic      | 0.8566 [0.848, 0.8638]  | 0.8403 [0.8315, 0.8487] | -0.0163 [-0.024, -0.008]           |
| 44     | Merged: TIES                 | 0.8697 [0.862, 0.8767]  | 0.8670 [0.8592, 0.8745] | -0.0027 [-0.010, +0.005]           |
| 44     | Merged: DARE-TIES            | 0.8573 [0.8488, 0.8651] | 0.8423 [0.8331, 0.8511] | -0.0150 [-0.023, -0.007]           |

## 2. Class C: do A and B claim it?

Claim = calibrated p ≥ 0.5 on the test rows of class C. In the overlapped setting A and B learned "C is not mine"; in the disjoint setting they never saw a C row.

| seed   | setting    | A claims C rows   | B claims C rows   | headline merge   | C precision   | C recall   | C F1   | true C → A   | true C → B   | true C → Other   |
|:-------|:-----------|:------------------|:------------------|:-----------------|:--------------|:-----------|:-------|:-------------|:-------------|:-----------------|
| 42     | overlapped | 0.001             | 0.011             | TIES             | 0.9127        | 0.7839     | 0.8434 | 0            | 1            | 195              |
| 42     | disjoint   | 0.006             | 0.411             | TIES             | 0.9965        | 0.9361     | 0.9653 | 0            | 24           | 34               |
| 43     | overlapped | 0.001             | 0.000             | TIES             | 0.9692        | 0.9713     | 0.9703 | 0            | 0            | 26               |
| 43     | disjoint   | 0.025             | 0.497             | TIES             | 0.9974        | 0.8523     | 0.9191 | 24           | 19           | 91               |
| 44     | overlapped | 0.000             | 0.024             | TIES             | 0.9439        | 0.8534     | 0.8964 | 0            | 0            | 133              |
| 44     | disjoint   | 0.029             | 0.523             | TIES             | 0.9859        | 0.8479     | 0.9117 | 5            | 39           | 94               |

## 3. Headline merge, disjoint − overlapped, over the seeds

3 seed(s): +0.0074, -0.0411, -0.0027; mean -0.0121 ± 0.0256 (SD).

