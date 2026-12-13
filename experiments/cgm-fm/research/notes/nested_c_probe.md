# Nested-C linear probe: embedding vs control on all harness tasks

- Script: `scripts/diag_nested_c_probe.py`
- Checkpoints: `models/checkpoints/a3_masktoken/best.pt`, `models/checkpoints/a3_masktoken_rep1/best.pt`, `models/checkpoints/a3_masktoken_s42/best.pt`
- Pretrain shards (leakage guard): `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`
- Cohorts: cgmacros, shanghai, hall; probe seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; device: mps
- Outer CV: `eval_harness.probe_task` (StratifiedKFold(5, shuffle, random_state=seed), reduced k for small classes; StandardScaler on the training fold; L2 logistic, class_weight balanced, max_iter 2000; average precision per fold, mean over folds).
- Nested C: grid [0.001, 0.01, 0.1, 1.0, 10.0], chosen per outer training fold by StratifiedKFold(min(3, minority count), shuffle, random_state=seed) mean average precision, ties to the smaller C; refit on the full outer training fold.
- The C=1 arms are asserted equal to `eval_harness.probe_task` for every task and every seed.
- ± is the population SD over probe seeds. The task mean is taken per seed, then summarized over seeds. Wins count tasks where the embedding arm's seed-mean exceeds the control arm's.

## Summary: task-mean PR AUC per checkpoint

| Arm | `a3_masktoken` | `a3_masktoken_rep1` | `a3_masktoken_s42` |
|---|---|---|---|
| emb C=1 | 0.663 ± 0.013 | 0.660 ± 0.012 | 0.661 ± 0.008 |
| emb nested | 0.666 ± 0.011 | 0.666 ± 0.009 | 0.659 ± 0.013 |
| ctrl C=1 | 0.629 ± 0.011 | 0.629 ± 0.011 | 0.629 ± 0.011 |
| ctrl nested | 0.628 ± 0.010 | 0.628 ± 0.010 | 0.628 ± 0.010 |
| wins: emb C=1 vs ctrl C=1 | 10/12 | 9/12 | 9/12 |
| wins: emb nested vs ctrl nested | 10/12 | 8/12 | 9/12 |
| wins: emb nested vs ctrl C=1 | 9/12 | 9/12 | 9/12 |

## `models/checkpoints/a3_masktoken/best.pt` (epoch 148)

### PR AUC per task, mean ± SD over 10 probe seeds

| Cohort | Task | N | N pos | emb C=1 | emb nested | ctrl C=1 | ctrl nested |
|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0.762 ± 0.058 | 0.810 ± 0.049 | 0.840 ± 0.041 | 0.841 ± 0.032 |
| cgmacros | insulin_resistance | 45 | 32 | 0.953 ± 0.009 | 0.943 ± 0.015 | 0.932 ± 0.013 | 0.923 ± 0.018 |
| cgmacros | hyperlipidemia | 45 | 23 | 0.679 ± 0.038 | 0.659 ± 0.046 | 0.576 ± 0.043 | 0.585 ± 0.041 |
| cgmacros | obesity | 45 | 23 | 0.881 ± 0.029 | 0.861 ± 0.024 | 0.701 ± 0.034 | 0.736 ± 0.055 |
| shanghai | hypoglycemia | 112 | 18 | 0.540 ± 0.039 | 0.511 ± 0.033 | 0.517 ± 0.032 | 0.511 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 50 | 0.663 ± 0.044 | 0.707 ± 0.035 | 0.623 ± 0.028 | 0.621 ± 0.028 |
| shanghai | obesity | 112 | 4 | 0.108 ± 0.015 | 0.154 ± 0.047 | 0.097 ± 0.027 | 0.059 ± 0.015 |
| hall | diabetes | 57 | 19 | 0.713 ± 0.035 | 0.723 ± 0.040 | 0.696 ± 0.037 | 0.721 ± 0.041 |
| hall | glucotype_severe | 57 | 22 | 0.996 ± 0.005 | 0.994 ± 0.005 | 0.990 ± 0.009 | 0.984 ± 0.015 |
| hall | insulin_resistance | 42 | 20 | 0.735 ± 0.050 | 0.788 ± 0.041 | 0.767 ± 0.027 | 0.765 ± 0.029 |
| hall | hyperlipidemia | 56 | 20 | 0.526 ± 0.058 | 0.462 ± 0.058 | 0.469 ± 0.025 | 0.494 ± 0.030 |
| hall | obesity | 57 | 8 | 0.397 ± 0.045 | 0.377 ± 0.060 | 0.344 ± 0.063 | 0.297 ± 0.026 |
| **mean** | 12 tasks |  |  | **0.663 ± 0.013** | **0.666 ± 0.011** | **0.629 ± 0.011** | **0.628 ± 0.010** |

### Wins vs control (task count, by seed-mean PR AUC)

| Comparison | Wins |
|---|---|
| emb C=1 vs ctrl C=1 | 10/12 |
| emb nested vs ctrl nested | 10/12 |
| emb nested vs ctrl C=1 | 9/12 |

### Chosen C, counted over (task, seed, outer fold)

| C | emb nested | ctrl nested |
|---|---|---|
| 0.001 | 137 | 171 |
| 0.01 | 58 | 51 |
| 0.1 | 94 | 83 |
| 1 | 124 | 101 |
| 10 | 177 | 184 |

### Chosen C per task, counted over (seed, outer fold)

| Cohort | Task | emb nested | ctrl nested |
|---|---|---|---|
| cgmacros | diabetes | 0.001: 28, 0.01: 4, 0.1: 8, 1: 6, 10: 4 | 0.001: 33, 0.01: 2, 0.1: 9, 1: 4, 10: 2 |
| cgmacros | insulin_resistance | 0.001: 11, 0.01: 5, 0.1: 4, 1: 11, 10: 19 | 0.001: 15, 0.01: 1, 0.1: 4, 1: 6, 10: 24 |
| cgmacros | hyperlipidemia | 0.001: 10, 0.01: 3, 0.1: 18, 1: 13, 10: 6 | 0.001: 17, 0.01: 5, 0.1: 11, 1: 4, 10: 13 |
| cgmacros | obesity | 0.001: 1, 0.1: 3, 1: 26, 10: 20 | 0.001: 4, 0.01: 1, 1: 3, 10: 42 |
| shanghai | hypoglycemia | 0.001: 7, 0.01: 3, 0.1: 10, 1: 17, 10: 13 | 0.001: 12, 0.01: 9, 0.1: 11, 1: 13, 10: 5 |
| shanghai | hyperlipidemia | 1: 1, 10: 49 | 0.001: 5, 0.01: 3, 0.1: 1, 1: 14, 10: 27 |
| shanghai | obesity | 0.1: 9, 1: 7, 10: 24 | 0.001: 7, 0.01: 3, 0.1: 1, 1: 6, 10: 23 |
| hall | diabetes | 0.001: 7, 0.01: 13, 0.1: 9, 1: 3, 10: 18 | 0.001: 31, 0.01: 9, 0.1: 7, 1: 2, 10: 1 |
| hall | glucotype_severe | 0.001: 31, 0.01: 12, 0.1: 7 | 0.001: 5, 0.1: 8, 1: 20, 10: 17 |
| hall | insulin_resistance | 0.001: 32, 0.01: 10, 0.1: 5, 1: 3 | 0.001: 18, 0.01: 5, 0.1: 10, 1: 10, 10: 7 |
| hall | hyperlipidemia | 0.001: 6, 0.01: 3, 0.1: 5, 1: 20, 10: 16 | 0.001: 15, 0.01: 9, 0.1: 13, 1: 8, 10: 5 |
| hall | obesity | 0.001: 4, 0.01: 5, 0.1: 16, 1: 17, 10: 8 | 0.001: 9, 0.01: 4, 0.1: 8, 1: 11, 10: 18 |

## `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)

### PR AUC per task, mean ± SD over 10 probe seeds

| Cohort | Task | N | N pos | emb C=1 | emb nested | ctrl C=1 | ctrl nested |
|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0.800 ± 0.057 | 0.838 ± 0.049 | 0.840 ± 0.041 | 0.841 ± 0.032 |
| cgmacros | insulin_resistance | 45 | 32 | 0.957 ± 0.012 | 0.943 ± 0.014 | 0.932 ± 0.013 | 0.923 ± 0.018 |
| cgmacros | hyperlipidemia | 45 | 23 | 0.684 ± 0.037 | 0.685 ± 0.045 | 0.576 ± 0.043 | 0.585 ± 0.041 |
| cgmacros | obesity | 45 | 23 | 0.868 ± 0.027 | 0.845 ± 0.029 | 0.701 ± 0.034 | 0.736 ± 0.055 |
| shanghai | hypoglycemia | 112 | 18 | 0.485 ± 0.043 | 0.468 ± 0.042 | 0.517 ± 0.032 | 0.511 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 50 | 0.694 ± 0.030 | 0.747 ± 0.027 | 0.623 ± 0.028 | 0.621 ± 0.028 |
| shanghai | obesity | 112 | 4 | 0.153 ± 0.021 | 0.151 ± 0.040 | 0.097 ± 0.027 | 0.059 ± 0.015 |
| hall | diabetes | 57 | 19 | 0.698 ± 0.050 | 0.708 ± 0.025 | 0.696 ± 0.037 | 0.721 ± 0.041 |
| hall | glucotype_severe | 57 | 22 | 0.996 ± 0.005 | 0.996 ± 0.005 | 0.990 ± 0.009 | 0.984 ± 0.015 |
| hall | insulin_resistance | 42 | 20 | 0.710 ± 0.038 | 0.804 ± 0.023 | 0.767 ± 0.027 | 0.765 ± 0.029 |
| hall | hyperlipidemia | 56 | 20 | 0.485 ± 0.046 | 0.440 ± 0.035 | 0.469 ± 0.025 | 0.494 ± 0.030 |
| hall | obesity | 57 | 8 | 0.396 ± 0.045 | 0.372 ± 0.074 | 0.344 ± 0.063 | 0.297 ± 0.026 |
| **mean** | 12 tasks |  |  | **0.660 ± 0.012** | **0.666 ± 0.009** | **0.629 ± 0.011** | **0.628 ± 0.010** |

### Wins vs control (task count, by seed-mean PR AUC)

| Comparison | Wins |
|---|---|
| emb C=1 vs ctrl C=1 | 9/12 |
| emb nested vs ctrl nested | 8/12 |
| emb nested vs ctrl C=1 | 9/12 |

### Chosen C, counted over (task, seed, outer fold)

| C | emb nested | ctrl nested |
|---|---|---|
| 0.001 | 188 | 171 |
| 0.01 | 60 | 51 |
| 0.1 | 89 | 83 |
| 1 | 109 | 101 |
| 10 | 144 | 184 |

### Chosen C per task, counted over (seed, outer fold)

| Cohort | Task | emb nested | ctrl nested |
|---|---|---|---|
| cgmacros | diabetes | 0.001: 34, 0.01: 2, 0.1: 5, 1: 4, 10: 5 | 0.001: 33, 0.01: 2, 0.1: 9, 1: 4, 10: 2 |
| cgmacros | insulin_resistance | 0.001: 19, 0.01: 5, 0.1: 2, 1: 16, 10: 8 | 0.001: 15, 0.01: 1, 0.1: 4, 1: 6, 10: 24 |
| cgmacros | hyperlipidemia | 0.001: 15, 0.01: 6, 0.1: 13, 1: 12, 10: 4 | 0.001: 17, 0.01: 5, 0.1: 11, 1: 4, 10: 13 |
| cgmacros | obesity | 0.001: 3, 0.01: 1, 0.1: 7, 1: 26, 10: 13 | 0.001: 4, 0.01: 1, 1: 3, 10: 42 |
| shanghai | hypoglycemia | 0.001: 4, 0.01: 8, 0.1: 20, 1: 13, 10: 5 | 0.001: 12, 0.01: 9, 0.1: 11, 1: 13, 10: 5 |
| shanghai | hyperlipidemia | 1: 1, 10: 49 | 0.001: 5, 0.01: 3, 0.1: 1, 1: 14, 10: 27 |
| shanghai | obesity | 0.1: 13, 1: 12, 10: 15 | 0.001: 7, 0.01: 3, 0.1: 1, 1: 6, 10: 23 |
| hall | diabetes | 0.001: 13, 0.01: 20, 0.1: 4, 1: 4, 10: 9 | 0.001: 31, 0.01: 9, 0.1: 7, 1: 2, 10: 1 |
| hall | glucotype_severe | 0.001: 50 | 0.001: 5, 0.1: 8, 1: 20, 10: 17 |
| hall | insulin_resistance | 0.001: 36, 0.01: 10, 0.1: 3, 1: 1 | 0.001: 18, 0.01: 5, 0.1: 10, 1: 10, 10: 7 |
| hall | hyperlipidemia | 0.001: 10, 0.01: 3, 0.1: 8, 1: 9, 10: 20 | 0.001: 15, 0.01: 9, 0.1: 13, 1: 8, 10: 5 |
| hall | obesity | 0.001: 4, 0.01: 5, 0.1: 14, 1: 11, 10: 16 | 0.001: 9, 0.01: 4, 0.1: 8, 1: 11, 10: 18 |

## `models/checkpoints/a3_masktoken_s42/best.pt` (epoch 149)

### PR AUC per task, mean ± SD over 10 probe seeds

| Cohort | Task | N | N pos | emb C=1 | emb nested | ctrl C=1 | ctrl nested |
|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0.768 ± 0.043 | 0.836 ± 0.044 | 0.840 ± 0.041 | 0.841 ± 0.032 |
| cgmacros | insulin_resistance | 45 | 32 | 0.957 ± 0.011 | 0.947 ± 0.015 | 0.932 ± 0.013 | 0.923 ± 0.018 |
| cgmacros | hyperlipidemia | 45 | 23 | 0.583 ± 0.038 | 0.607 ± 0.048 | 0.576 ± 0.043 | 0.585 ± 0.041 |
| cgmacros | obesity | 45 | 23 | 0.864 ± 0.035 | 0.825 ± 0.033 | 0.701 ± 0.034 | 0.736 ± 0.055 |
| shanghai | hypoglycemia | 112 | 18 | 0.580 ± 0.046 | 0.517 ± 0.049 | 0.517 ± 0.032 | 0.511 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 50 | 0.701 ± 0.037 | 0.702 ± 0.031 | 0.623 ± 0.028 | 0.621 ± 0.028 |
| shanghai | obesity | 112 | 4 | 0.178 ± 0.031 | 0.149 ± 0.028 | 0.097 ± 0.027 | 0.059 ± 0.015 |
| hall | diabetes | 57 | 19 | 0.682 ± 0.049 | 0.701 ± 0.030 | 0.696 ± 0.037 | 0.721 ± 0.041 |
| hall | glucotype_severe | 57 | 22 | 0.994 ± 0.005 | 0.998 ± 0.004 | 0.990 ± 0.009 | 0.984 ± 0.015 |
| hall | insulin_resistance | 42 | 20 | 0.747 ± 0.025 | 0.784 ± 0.039 | 0.767 ± 0.027 | 0.765 ± 0.029 |
| hall | hyperlipidemia | 56 | 20 | 0.501 ± 0.060 | 0.468 ± 0.060 | 0.469 ± 0.025 | 0.494 ± 0.030 |
| hall | obesity | 57 | 8 | 0.377 ± 0.064 | 0.376 ± 0.034 | 0.344 ± 0.063 | 0.297 ± 0.026 |
| **mean** | 12 tasks |  |  | **0.661 ± 0.008** | **0.659 ± 0.013** | **0.629 ± 0.011** | **0.628 ± 0.010** |

### Wins vs control (task count, by seed-mean PR AUC)

| Comparison | Wins |
|---|---|
| emb C=1 vs ctrl C=1 | 9/12 |
| emb nested vs ctrl nested | 9/12 |
| emb nested vs ctrl C=1 | 9/12 |

### Chosen C, counted over (task, seed, outer fold)

| C | emb nested | ctrl nested |
|---|---|---|
| 0.001 | 193 | 171 |
| 0.01 | 66 | 51 |
| 0.1 | 95 | 83 |
| 1 | 105 | 101 |
| 10 | 131 | 184 |

### Chosen C per task, counted over (seed, outer fold)

| Cohort | Task | emb nested | ctrl nested |
|---|---|---|---|
| cgmacros | diabetes | 0.001: 38, 0.01: 2, 0.1: 4, 1: 4, 10: 2 | 0.001: 33, 0.01: 2, 0.1: 9, 1: 4, 10: 2 |
| cgmacros | insulin_resistance | 0.001: 27, 0.01: 2, 0.1: 6, 1: 5, 10: 10 | 0.001: 15, 0.01: 1, 0.1: 4, 1: 6, 10: 24 |
| cgmacros | hyperlipidemia | 0.001: 20, 0.01: 4, 0.1: 2, 1: 9, 10: 15 | 0.001: 17, 0.01: 5, 0.1: 11, 1: 4, 10: 13 |
| cgmacros | obesity | 0.001: 2, 0.01: 1, 0.1: 14, 1: 27, 10: 6 | 0.001: 4, 0.01: 1, 1: 3, 10: 42 |
| shanghai | hypoglycemia | 0.001: 1, 0.01: 4, 0.1: 17, 1: 12, 10: 16 | 0.001: 12, 0.01: 9, 0.1: 11, 1: 13, 10: 5 |
| shanghai | hyperlipidemia | 0.001: 1, 1: 12, 10: 37 | 0.001: 5, 0.01: 3, 0.1: 1, 1: 14, 10: 27 |
| shanghai | obesity | 0.001: 3, 0.01: 7, 0.1: 7, 1: 9, 10: 14 | 0.001: 7, 0.01: 3, 0.1: 1, 1: 6, 10: 23 |
| hall | diabetes | 0.001: 11, 0.01: 22, 0.1: 8, 1: 4, 10: 5 | 0.001: 31, 0.01: 9, 0.1: 7, 1: 2, 10: 1 |
| hall | glucotype_severe | 0.001: 47, 0.01: 3 | 0.001: 5, 0.1: 8, 1: 20, 10: 17 |
| hall | insulin_resistance | 0.001: 34, 0.01: 10, 0.1: 3, 1: 1, 10: 2 | 0.001: 18, 0.01: 5, 0.1: 10, 1: 10, 10: 7 |
| hall | hyperlipidemia | 0.001: 6, 0.01: 4, 0.1: 8, 1: 15, 10: 17 | 0.001: 15, 0.01: 9, 0.1: 13, 1: 8, 10: 5 |
| hall | obesity | 0.001: 3, 0.01: 7, 0.1: 26, 1: 7, 10: 7 | 0.001: 9, 0.01: 4, 0.1: 8, 1: 11, 10: 18 |
