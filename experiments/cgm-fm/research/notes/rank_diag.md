# Embedding rank diagnostics: PC identity and top-k probe

- Script: `scripts/diag_rank.py`
- Checkpoints: `models/checkpoints/a3_masktoken/best.pt`, `models/checkpoints/a3_masktoken_rep1/best.pt`, `models/checkpoints/a3_masktoken_s42/best.pt`
- Pretrain shards (leakage guard): `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/azt1d.npz`, `data/processed/manchester.npz`
- Cohorts: cgmacros, shanghai, hall; probe seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; device: mps
- Subject embeddings: `eval_harness.embed_subjects` (harness baseline). Mean glucose: the control's first statistic (`eval_harness.handcrafted_features`).
- PCA: one fit per checkpoint on all eval subjects of all cohorts together (unsupervised; it sees test-fold subjects). R² = squared Pearson correlation of PC scores with mean glucose.
- Probe: `eval_harness.probe_task` (StandardScaler + L2 logistic, C=1, balanced, StratifiedKFold(5)). Cells: PR AUC mean ± SD over probe seeds; the task-mean row averages tasks within each seed first. k=128 is the full rotation (whitened after standardization), not the raw baseline.

## Summary: task-mean PR AUC per checkpoint

| Arm | `a3_masktoken` | `a3_masktoken_rep1` | `a3_masktoken_s42` | Mean |
|---|---|---|---|---|
| k=1 | 0.613 ± 0.010 | 0.618 ± 0.008 | 0.616 ± 0.009 | 0.616 |
| k=2 | 0.629 ± 0.010 | 0.634 ± 0.006 | 0.635 ± 0.009 | 0.632 |
| k=5 | 0.641 ± 0.012 | 0.648 ± 0.011 | 0.644 ± 0.011 | 0.644 |
| k=10 | 0.648 ± 0.007 | 0.649 ± 0.011 | 0.627 ± 0.012 | 0.641 |
| k=32 | 0.608 ± 0.011 | 0.609 ± 0.016 | 0.586 ± 0.009 | 0.601 |
| k=128 | 0.580 ± 0.017 | 0.564 ± 0.012 | 0.547 ± 0.013 | 0.564 |
| raw 128-D | 0.663 ± 0.013 | 0.660 ± 0.012 | 0.661 ± 0.008 | 0.661 |
| control | 0.629 ± 0.011 | 0.629 ± 0.011 | 0.629 ± 0.011 | 0.629 |

## `models/checkpoints/a3_masktoken/best.pt` (epoch 148)

PCA on 214 eval subjects; cumulative variance at k = 1: 0.9013, 2: 0.9792, 5: 0.9983, 10: 0.9996, 32: 1.0000, 128: 1.0000.

### (a) PC identity: R² with per-subject mean glucose

| PC | Variance share | R² pooled | R² cgmacros | R² shanghai | R² hall |
|---|---|---|---|---|---|
| PC1 | 0.901 | 0.959 | 0.963 | 0.939 | 0.949 |
| PC2 | 0.078 | 0.031 | 0.208 | 0.090 | 0.689 |
| PC3 | 0.014 | 0.001 | 0.158 | 0.168 | 0.091 |

### (b) Top-k PC probe

| Cohort | Task | N | k=1 | k=2 | k=5 | k=10 | k=32 | k=128 | raw 128-D | control |
|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.833 ± 0.038 | 0.851 ± 0.037 | 0.736 ± 0.046 | 0.727 ± 0.057 | 0.764 ± 0.041 | 0.784 ± 0.063 | 0.762 ± 0.058 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.946 ± 0.013 | 0.946 ± 0.013 | 0.970 ± 0.009 | 0.967 ± 0.014 | 0.898 ± 0.020 | 0.903 ± 0.018 | 0.953 ± 0.009 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.675 ± 0.058 | 0.611 ± 0.042 | 0.686 ± 0.028 | 0.624 ± 0.032 | 0.707 ± 0.034 | 0.633 ± 0.035 | 0.679 ± 0.038 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.724 ± 0.020 | 0.720 ± 0.040 | 0.906 ± 0.031 | 0.855 ± 0.025 | 0.766 ± 0.032 | 0.834 ± 0.044 | 0.881 ± 0.029 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.198 ± 0.024 | 0.490 ± 0.022 | 0.496 ± 0.047 | 0.474 ± 0.048 | 0.354 ± 0.058 | 0.341 ± 0.040 | 0.540 ± 0.039 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.601 ± 0.044 | 0.596 ± 0.019 | 0.537 ± 0.024 | 0.654 ± 0.044 | 0.647 ± 0.021 | 0.664 ± 0.022 | 0.663 ± 0.044 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.054 ± 0.005 | 0.059 ± 0.008 | 0.136 ± 0.017 | 0.188 ± 0.045 | 0.230 ± 0.077 | 0.101 ± 0.026 | 0.108 ± 0.015 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.697 ± 0.035 | 0.689 ± 0.038 | 0.700 ± 0.042 | 0.709 ± 0.042 | 0.741 ± 0.040 | 0.566 ± 0.047 | 0.713 ± 0.035 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 0.995 ± 0.004 | 0.981 ± 0.008 | 0.979 ± 0.011 | 0.952 ± 0.015 | 0.892 ± 0.024 | 0.816 ± 0.040 | 0.996 ± 0.005 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.811 ± 0.024 | 0.812 ± 0.024 | 0.742 ± 0.040 | 0.742 ± 0.050 | 0.609 ± 0.051 | 0.681 ± 0.059 | 0.735 ± 0.050 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.477 ± 0.032 | 0.458 ± 0.047 | 0.461 ± 0.066 | 0.478 ± 0.031 | 0.411 ± 0.049 | 0.442 ± 0.046 | 0.526 ± 0.058 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.349 ± 0.056 | 0.331 ± 0.044 | 0.341 ± 0.071 | 0.413 ± 0.073 | 0.273 ± 0.027 | 0.198 ± 0.031 | 0.397 ± 0.045 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.613 ± 0.010 | 0.629 ± 0.010 | 0.641 ± 0.012 | 0.648 ± 0.007 | 0.608 ± 0.011 | 0.580 ± 0.017 | 0.663 ± 0.013 | 0.629 ± 0.011 |
|  | wins vs control |  | 8/12 | 5/12 | 5/12 | 8/12 | 5/12 | 4/12 | 10/12 |  |

## `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)

PCA on 214 eval subjects; cumulative variance at k = 1: 0.9350, 2: 0.9830, 5: 0.9985, 10: 0.9996, 32: 1.0000, 128: 1.0000.

### (a) PC identity: R² with per-subject mean glucose

| PC | Variance share | R² pooled | R² cgmacros | R² shanghai | R² hall |
|---|---|---|---|---|---|
| PC1 | 0.935 | 0.983 | 0.979 | 0.976 | 0.981 |
| PC2 | 0.048 | 0.009 | 0.227 | 0.076 | 0.883 |
| PC3 | 0.010 | 0.000 | 0.027 | 0.024 | 0.033 |

### (b) Top-k PC probe

| Cohort | Task | N | k=1 | k=2 | k=5 | k=10 | k=32 | k=128 | raw 128-D | control |
|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.845 ± 0.040 | 0.851 ± 0.037 | 0.753 ± 0.058 | 0.710 ± 0.066 | 0.737 ± 0.039 | 0.821 ± 0.066 | 0.800 ± 0.057 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.950 ± 0.010 | 0.946 ± 0.014 | 0.972 ± 0.012 | 0.938 ± 0.015 | 0.884 ± 0.021 | 0.888 ± 0.019 | 0.957 ± 0.012 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.697 ± 0.047 | 0.611 ± 0.057 | 0.706 ± 0.043 | 0.651 ± 0.031 | 0.618 ± 0.050 | 0.640 ± 0.043 | 0.684 ± 0.037 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.726 ± 0.023 | 0.795 ± 0.028 | 0.865 ± 0.025 | 0.889 ± 0.029 | 0.744 ± 0.032 | 0.659 ± 0.034 | 0.868 ± 0.027 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.173 ± 0.018 | 0.442 ± 0.026 | 0.505 ± 0.046 | 0.467 ± 0.053 | 0.398 ± 0.047 | 0.228 ± 0.025 | 0.485 ± 0.043 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.621 ± 0.015 | 0.581 ± 0.021 | 0.517 ± 0.025 | 0.675 ± 0.019 | 0.696 ± 0.023 | 0.728 ± 0.029 | 0.694 ± 0.030 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.055 ± 0.007 | 0.059 ± 0.006 | 0.161 ± 0.027 | 0.157 ± 0.033 | 0.173 ± 0.064 | 0.104 ± 0.028 | 0.153 ± 0.021 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.702 ± 0.033 | 0.698 ± 0.032 | 0.754 ± 0.038 | 0.702 ± 0.058 | 0.671 ± 0.028 | 0.529 ± 0.042 | 0.698 ± 0.050 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 0.998 ± 0.004 | 0.994 ± 0.007 | 0.985 ± 0.006 | 0.974 ± 0.014 | 0.914 ± 0.022 | 0.942 ± 0.025 | 0.996 ± 0.005 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.809 ± 0.024 | 0.811 ± 0.024 | 0.762 ± 0.048 | 0.715 ± 0.047 | 0.670 ± 0.059 | 0.617 ± 0.037 | 0.710 ± 0.038 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.493 ± 0.033 | 0.446 ± 0.036 | 0.481 ± 0.048 | 0.563 ± 0.056 | 0.423 ± 0.040 | 0.441 ± 0.039 | 0.485 ± 0.046 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.344 ± 0.059 | 0.369 ± 0.052 | 0.317 ± 0.063 | 0.343 ± 0.050 | 0.383 ± 0.055 | 0.174 ± 0.018 | 0.396 ± 0.045 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.618 ± 0.008 | 0.634 ± 0.006 | 0.648 ± 0.011 | 0.649 ± 0.011 | 0.609 ± 0.016 | 0.564 ± 0.012 | 0.660 ± 0.012 | 0.629 ± 0.011 |
|  | wins vs control |  | 8/12 | 8/12 | 6/12 | 7/12 | 5/12 | 3/12 | 9/12 |  |

## `models/checkpoints/a3_masktoken_s42/best.pt` (epoch 149)

PCA on 214 eval subjects; cumulative variance at k = 1: 0.9551, 2: 0.9897, 5: 0.9987, 10: 0.9996, 32: 1.0000, 128: 1.0000.

### (a) PC identity: R² with per-subject mean glucose

| PC | Variance share | R² pooled | R² cgmacros | R² shanghai | R² hall |
|---|---|---|---|---|---|
| PC1 | 0.955 | 0.982 | 0.981 | 0.977 | 0.962 |
| PC2 | 0.035 | 0.010 | 0.212 | 0.052 | 0.766 |
| PC3 | 0.006 | 0.000 | 0.144 | 0.147 | 0.010 |

### (b) Top-k PC probe

| Cohort | Task | N | k=1 | k=2 | k=5 | k=10 | k=32 | k=128 | raw 128-D | control |
|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.842 ± 0.035 | 0.853 ± 0.036 | 0.749 ± 0.042 | 0.663 ± 0.039 | 0.687 ± 0.071 | 0.622 ± 0.056 | 0.768 ± 0.043 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.952 ± 0.010 | 0.952 ± 0.011 | 0.963 ± 0.012 | 0.955 ± 0.017 | 0.894 ± 0.021 | 0.966 ± 0.017 | 0.957 ± 0.011 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.683 ± 0.053 | 0.598 ± 0.042 | 0.674 ± 0.049 | 0.614 ± 0.037 | 0.606 ± 0.030 | 0.553 ± 0.049 | 0.583 ± 0.038 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.732 ± 0.023 | 0.808 ± 0.028 | 0.881 ± 0.030 | 0.811 ± 0.036 | 0.756 ± 0.024 | 0.747 ± 0.035 | 0.864 ± 0.035 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.176 ± 0.023 | 0.411 ± 0.036 | 0.517 ± 0.036 | 0.454 ± 0.045 | 0.374 ± 0.054 | 0.337 ± 0.055 | 0.580 ± 0.046 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.624 ± 0.015 | 0.596 ± 0.021 | 0.539 ± 0.032 | 0.685 ± 0.019 | 0.697 ± 0.037 | 0.601 ± 0.030 | 0.701 ± 0.037 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.053 ± 0.004 | 0.082 ± 0.007 | 0.180 ± 0.074 | 0.224 ± 0.053 | 0.101 ± 0.020 | 0.134 ± 0.022 | 0.178 ± 0.031 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.695 ± 0.037 | 0.687 ± 0.037 | 0.712 ± 0.043 | 0.636 ± 0.047 | 0.606 ± 0.061 | 0.475 ± 0.030 | 0.682 ± 0.049 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 1.000 ± 0.000 | 0.994 ± 0.005 | 0.985 ± 0.010 | 0.969 ± 0.016 | 0.887 ± 0.032 | 0.807 ± 0.046 | 0.994 ± 0.005 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.812 ± 0.025 | 0.810 ± 0.025 | 0.759 ± 0.033 | 0.729 ± 0.040 | 0.638 ± 0.037 | 0.660 ± 0.046 | 0.747 ± 0.025 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.465 ± 0.037 | 0.491 ± 0.040 | 0.426 ± 0.032 | 0.516 ± 0.049 | 0.455 ± 0.033 | 0.449 ± 0.028 | 0.501 ± 0.060 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.355 ± 0.056 | 0.340 ± 0.062 | 0.338 ± 0.049 | 0.263 ± 0.028 | 0.331 ± 0.045 | 0.217 ± 0.037 | 0.377 ± 0.064 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.616 ± 0.009 | 0.635 ± 0.009 | 0.644 ± 0.011 | 0.627 ± 0.012 | 0.586 ± 0.009 | 0.547 ± 0.013 | 0.661 ± 0.008 | 0.629 ± 0.011 |
|  | wins vs control |  | 8/12 | 7/12 | 5/12 | 6/12 | 4/12 | 3/12 | 9/12 |  |

## Reading (added after the run)

- **Cross-check.** Raw 128-D task means (0.663, 0.660, 0.661) and control (0.629) equal the baselines of `nested_c_probe.md`, `regime_pool.md` and `day_agg.md`.
- **PC1 is mean glucose.** It carries 90-96% of the subject-embedding variance and correlates with per-subject mean glucose at R² 0.96-0.98 pooled and 0.94-0.98 within each cohort, on all three checkpoints. Five components carry 99.8%.
  - PC2 (3.5-7.8% of variance) is unrelated to mean glucose pooled (R² 0.01-0.03), but within Hall it tracks it (R² 0.69-0.88). Within the healthy, narrow-range Hall cohort, level variation lies partly off the pooled PC1.
- **No top-k subset matches the raw embedding on the task mean.** k=1 0.616, k=2 0.632, k=5 0.644, k=10 0.641, k=32 0.601, k=128 0.564, against raw 128-D 0.661 (control 0.629).
  - The full rotation (k=128) is the worst arm. After the probe's per-feature standardization it is the whitened embedding, which gives every near-empty component the same weight as PC1.
  - Standardizing the raw 128 dimensions does not do that: L2 shrinkage on raw dimensions still falls mostly on low-variance directions. The earlier hypothesis that per-dimension standardization of the raw embedding amplifies noise is therefore not supported. The amplification happens in PC space (whitening), not on the raw dimensions.
- **Tasks split by what they need (means over checkpoints):**
  - **Level tasks** do best on PC1 alone:
    - CGMacros diabetes: 0.840 at k=1 and 0.852 at k=2, versus 0.777 raw and 0.840 control.
    - Hall insulin resistance: 0.811 at k=1-2, versus 0.731 raw and 0.767 control.
    - Hall glucotype: 0.998 at k=1.
    - Both diabetes-type tasks therefore lose ground in the raw 128-D probe, because the extra dimensions dilute PC1.
  - **Non-level tasks** need the smaller components:
    - Shanghai hypoglycemia: 0.182 at k=1 rising to 0.506 at k=5 and 0.535 raw.
    - CGMacros obesity: 0.727 at k=1, 0.884 at k=5.
    - Shanghai obesity rises from 0.054 at k=1 to 0.190 at k=10.
  - The raw 128-D probe is a compromise across these, and the best single k differs by task.
- **Implications.**
  - The embedding is mean glucose plus a few secondary directions that carry hypoglycemia- and obesity-related signal.
  - The CGMacros diabetes gap to the control closes when the probe is restricted to PC1-2.
  - A per-task choice of k (or a probe that weights components by variance, as ridge on raw dimensions partly does) could help, but it has to be chosen inside training folds: picking k by these reported numbers would be biased. Nested C on the raw embedding did not help (`nested_c_probe.md`).
- **Caveats.** PCA was fit on all eval subjects (unsupervised, includes test-fold subjects). Per-task bests above are read off the reported grid, not nested.
