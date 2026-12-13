# Proposal 1: level recoverability and 3-way CGMacros diabetes probe

- Script: `scripts/diag_level_recoverability.py`
- Checkpoints: `models/checkpoints/a3_masktoken/best.pt`, `models/checkpoints/a3_masktoken_rep1/best.pt`, `models/checkpoints/a3_masktoken_s42/best.pt`
- Pretrain shards (leakage guard): `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/azt1d.npz`, `data/processed/manchester.npz`
- Cohorts for R²: cgmacros, shanghai, hall; probe seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; device: mps
- Probe protocol: StandardScaler + L2 logistic (class_weight balanced, max_iter 2000), StratifiedKFold(5, shuffle), average precision per fold, mean over folds. Asserted equal to `eval_harness.probe_task` at C=1, seed 0, for every arm.

## Summary: CGMacros diabetes PR AUC, seed-mean per checkpoint

| Arm | `a3_masktoken` | `a3_masktoken_rep1` | `a3_masktoken_s42` | Mean |
|---|---|---|---|---|
| embedding (128-D) | 0.762 | 0.800 | 0.768 | 0.776 |
| stats (6-D) | 0.840 | 0.840 | 0.840 | 0.840 |
| concat (134-D) | 0.758 | 0.770 | 0.729 | 0.752 |

## `models/checkpoints/a3_masktoken/best.pt` (epoch 148)

### (a) R² of control statistics from the 128-D embedding (out-of-fold ridge)

| Subjects | N | mean | SD | CV | %<70 | %70-180 | %>180 |
|---|---|---|---|---|---|---|---|
| pooled | 214 | 0.995 | 0.915 | 0.800 | 0.740 | 0.960 | 0.979 |
| cgmacros | 45 | 0.991 | 0.906 | 0.798 | 0.485 | 0.973 | 0.986 |
| hall | 57 | 0.967 | 0.707 | 0.488 | 0.803 | 0.798 | 0.615 |
| shanghai | 112 | 0.996 | 0.851 | 0.646 | 0.727 | 0.947 | 0.968 |

### (b, c) CGMacros diabetes, three arms (N=45, 14 positive)

| Arm | PR AUC, seed 0 | Mean ± SD over 10 seeds | Range |
|---|---|---|---|
| embedding (128-D) | 0.776 | 0.762 ± 0.058 | 0.661-0.846 |
| stats (6-D) | 0.906 | 0.840 ± 0.041 | 0.778-0.906 |
| concat (134-D) | 0.776 | 0.758 ± 0.049 | 0.690-0.846 |

### (d) Embedding arm vs logistic C

| C | PR AUC mean ± SD over 10 seeds |
|---|---|
| 0.01 | 0.842 ± 0.037 |
| 0.1 | 0.830 ± 0.034 |
| 1 | 0.762 ± 0.058 |
| 10 | 0.781 ± 0.060 |
| 100 | 0.822 ± 0.059 |

## `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)

### (a) R² of control statistics from the 128-D embedding (out-of-fold ridge)

| Subjects | N | mean | SD | CV | %<70 | %70-180 | %>180 |
|---|---|---|---|---|---|---|---|
| pooled | 214 | 0.996 | 0.916 | 0.810 | 0.666 | 0.947 | 0.983 |
| cgmacros | 45 | 0.991 | 0.889 | 0.779 | 0.250 | 0.967 | 0.985 |
| hall | 57 | 0.971 | 0.680 | 0.483 | 0.798 | 0.722 | 0.578 |
| shanghai | 112 | 0.996 | 0.859 | 0.676 | 0.640 | 0.928 | 0.977 |

### (b, c) CGMacros diabetes, three arms (N=45, 14 positive)

| Arm | PR AUC, seed 0 | Mean ± SD over 10 seeds | Range |
|---|---|---|---|
| embedding (128-D) | 0.818 | 0.800 ± 0.057 | 0.689-0.874 |
| stats (6-D) | 0.906 | 0.840 ± 0.041 | 0.778-0.906 |
| concat (134-D) | 0.824 | 0.770 ± 0.072 | 0.611-0.863 |

### (d) Embedding arm vs logistic C

| C | PR AUC mean ± SD over 10 seeds |
|---|---|
| 0.01 | 0.841 ± 0.033 |
| 0.1 | 0.825 ± 0.031 |
| 1 | 0.800 ± 0.057 |
| 10 | 0.810 ± 0.066 |
| 100 | 0.797 ± 0.064 |

## `models/checkpoints/a3_masktoken_s42/best.pt` (epoch 149)

### (a) R² of control statistics from the 128-D embedding (out-of-fold ridge)

| Subjects | N | mean | SD | CV | %<70 | %70-180 | %>180 |
|---|---|---|---|---|---|---|---|
| pooled | 214 | 0.996 | 0.923 | 0.820 | 0.788 | 0.963 | 0.982 |
| cgmacros | 45 | 0.993 | 0.901 | 0.772 | 0.452 | 0.972 | 0.989 |
| hall | 57 | 0.966 | 0.725 | 0.523 | 0.834 | 0.782 | 0.459 |
| shanghai | 112 | 0.997 | 0.868 | 0.695 | 0.787 | 0.953 | 0.974 |

### (b, c) CGMacros diabetes, three arms (N=45, 14 positive)

| Arm | PR AUC, seed 0 | Mean ± SD over 10 seeds | Range |
|---|---|---|---|
| embedding (128-D) | 0.758 | 0.768 ± 0.043 | 0.677-0.840 |
| stats (6-D) | 0.906 | 0.840 ± 0.041 | 0.778-0.906 |
| concat (134-D) | 0.758 | 0.729 ± 0.037 | 0.650-0.762 |

### (d) Embedding arm vs logistic C

| C | PR AUC mean ± SD over 10 seeds |
|---|---|
| 0.01 | 0.840 ± 0.039 |
| 0.1 | 0.826 ± 0.037 |
| 1 | 0.768 ± 0.043 |
| 10 | 0.685 ± 0.061 |
| 100 | 0.618 ± 0.076 |

## Reading (added after the run)

- **Cross-check.** The seed-0 embedding arm (0.776, 0.818, 0.758) and the seed-0 stats arm (0.906) equal the CGMacros diabetes cells of the three A3 harness reports, and the local probe was asserted equal to `eval_harness.probe_task` at C=1.
- **Level is in the embedding.** Mean glucose is recovered with out-of-fold R² 0.995-0.996 pooled and 0.966-0.997 within every cohort, on all three checkpoints. %>180 is 0.98-0.99 within CGMacros. Mechanism C (level lost through normalization or the objective) is not supported. Lower R² sits where the statistic barely varies: %<70 within CGMacros (0.25-0.49) and %>180 within Hall (0.46-0.62).
- **The control's 0.906 is a favorable split.** Over probe seeds 0-9 the stats arm averages 0.840 ± 0.041; seed 0 is its best of ten. The harness-reported gap (0.784 vs 0.906 averaged over checkpoints) shrinks to 0.777 vs 0.840 averaged over seeds.
- **Stronger regularization closes the rest.** At C=0.01 the embedding arm scores 0.842, 0.841 and 0.840 on the three checkpoints, equal to the stats arm's 0.840, with seed SD 0.033-0.039. The spread between checkpoints shrinks from 0.038 at C=1 to 0.002. At C=1 (the harness default) the 128-D probe is under-regularized for 36 training subjects. On this task the diabetes gap is a probe-extraction problem (mechanism A), not missing information.
- **Concatenation doesn't help at C=1.** 0.729-0.770, below stats alone: 128 weakly regularized dimensions dilute the 6 strong ones. Concatenation at low C was not run.
- **Caveat.** C was picked from a 5-value grid evaluated on the same folds that are reported (not nested), so the C=0.01 numbers carry a small optimistic bias. That they agree across all three checkpoints argues against a lucky pick. This is one task (CGMacros diabetes, N=45). Whether low C helps the other 11 tasks is untested.
