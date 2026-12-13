# Multi-day aggregation diagnostic and embedding health check

- Script: `scripts/diag_day_agg.py`
- Checkpoints: `models/checkpoints/a3_masktoken/best.pt`, `models/checkpoints/a3_masktoken_rep1/best.pt`, `models/checkpoints/a3_masktoken_s42/best.pt`
- Pretrain shards (leakage guard): `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/azt1d.npz`, `data/processed/manchester.npz`
- Cohorts: cgmacros, shanghai, hall; probe seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; device: mps
- Day embedding: `GlucoFMStyleJEPA.encode` (48-token mean, 128-D). Subject variants: mean over days (asserted equal to `eval_harness.embed_subjects`), per-dimension max over days, and mean of the 3 days with the highest mean observed glucose (all days if fewer than 3).
- Probe: `eval_harness.probe_task` (L2 logistic, C=1, balanced, StratifiedKFold(5)). Cells: PR AUC mean ± SD over probe seeds; the task-mean row averages tasks within each seed first.
- Health: effective rank = participation ratio (sum λ)² / sum λ² of the covariance eigenvalues; per-dimension std on raw (unstandardized) embeddings. With N rows the rank cannot exceed N-1, so per-cohort subject-level values are capped (44 for CGMacros); the day-level rows are not.

## Summary: task-mean PR AUC per checkpoint

| Variant | `a3_masktoken` | `a3_masktoken_rep1` | `a3_masktoken_s42` | Mean |
|---|---|---|---|---|
| mean (baseline) | 0.663 ± 0.013 | 0.660 ± 0.012 | 0.661 ± 0.008 | 0.661 |
| max | 0.638 ± 0.018 | 0.628 ± 0.010 | 0.627 ± 0.012 | 0.631 |
| top-3 glucose days | 0.641 ± 0.011 | 0.653 ± 0.013 | 0.634 ± 0.011 | 0.643 |
| control | 0.629 ± 0.011 | 0.629 ± 0.011 | 0.629 ± 0.011 | 0.629 |

## `models/checkpoints/a3_masktoken/best.pt` (epoch 148)

### Probe, by day-to-subject aggregation

| Cohort | Task | N | mean (baseline) | max | top-3 glucose days | Δ max | Δ top-3 | control |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.762 ± 0.058 | 0.737 ± 0.030 | 0.761 ± 0.055 | -0.025 | -0.001 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.953 ± 0.009 | 0.913 ± 0.017 | 0.933 ± 0.014 | -0.039 | -0.019 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.679 ± 0.038 | 0.729 ± 0.039 | 0.653 ± 0.027 | +0.049 | -0.027 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.881 ± 0.029 | 0.844 ± 0.030 | 0.827 ± 0.033 | -0.037 | -0.054 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.540 ± 0.039 | 0.436 ± 0.047 | 0.455 ± 0.019 | -0.104 | -0.085 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.663 ± 0.044 | 0.646 ± 0.031 | 0.666 ± 0.032 | -0.018 | +0.003 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.108 ± 0.015 | 0.163 ± 0.061 | 0.066 ± 0.008 | +0.055 | -0.042 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.713 ± 0.035 | 0.650 ± 0.043 | 0.651 ± 0.058 | -0.063 | -0.062 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 0.996 ± 0.005 | 0.966 ± 0.017 | 0.989 ± 0.006 | -0.031 | -0.007 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.735 ± 0.050 | 0.764 ± 0.031 | 0.731 ± 0.026 | +0.029 | -0.004 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.526 ± 0.058 | 0.458 ± 0.036 | 0.596 ± 0.059 | -0.068 | +0.071 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.397 ± 0.045 | 0.356 ± 0.039 | 0.361 ± 0.048 | -0.042 | -0.037 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.663 ± 0.013 | 0.638 ± 0.018 | 0.641 ± 0.011 | -0.025 | -0.022 | 0.629 ± 0.011 |

Wins vs control (seed-mean): mean (baseline) 10/12, max 5/12, top-3 glucose days 6/12

### Embedding health (baseline embeddings)

| Cohort | Level | N | Effective rank (PR) | PCs for 90% | PCs for 99% | Dim std min | Dim std median | Dim std max | Max/min std |
|---|---|---|---|---|---|---|---|---|---|
| cgmacros | subjects | 45 | 1.2 | 1 | 3 | 0.0157 | 0.1015 | 0.3016 | 19 |
| cgmacros | days | 533 | 1.7 | 2 | 4 | 0.0280 | 0.1379 | 0.3714 | 13 |
| shanghai | subjects | 112 | 1.3 | 2 | 3 | 0.0145 | 0.1170 | 0.3499 | 24 |
| shanghai | days | 1473 | 1.9 | 2 | 4 | 0.0388 | 0.1644 | 0.4407 | 11 |
| hall | subjects | 57 | 1.2 | 1 | 3 | 0.0117 | 0.0587 | 0.2153 | 18 |
| hall | days | 473 | 1.4 | 2 | 3 | 0.0283 | 0.1070 | 0.3986 | 14 |
| all cohorts | subjects | 214 | 1.2 | 1 | 3 | 0.0160 | 0.1237 | 0.3796 | 24 |
| all cohorts | days | 2479 | 1.7 | 2 | 4 | 0.0362 | 0.1633 | 0.4546 | 13 |

## `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)

### Probe, by day-to-subject aggregation

| Cohort | Task | N | mean (baseline) | max | top-3 glucose days | Δ max | Δ top-3 | control |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.800 ± 0.057 | 0.746 ± 0.040 | 0.763 ± 0.053 | -0.054 | -0.036 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.957 ± 0.012 | 0.955 ± 0.010 | 0.924 ± 0.011 | -0.002 | -0.033 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.684 ± 0.037 | 0.675 ± 0.033 | 0.658 ± 0.021 | -0.009 | -0.026 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.868 ± 0.027 | 0.799 ± 0.052 | 0.863 ± 0.034 | -0.069 | -0.005 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.485 ± 0.043 | 0.433 ± 0.027 | 0.473 ± 0.042 | -0.052 | -0.011 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.694 ± 0.030 | 0.574 ± 0.035 | 0.692 ± 0.023 | -0.121 | -0.003 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.153 ± 0.021 | 0.094 ± 0.027 | 0.132 ± 0.018 | -0.059 | -0.021 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.698 ± 0.050 | 0.644 ± 0.038 | 0.607 ± 0.053 | -0.054 | -0.091 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 0.996 ± 0.005 | 0.960 ± 0.016 | 0.982 ± 0.014 | -0.036 | -0.014 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.710 ± 0.038 | 0.715 ± 0.043 | 0.716 ± 0.031 | +0.004 | +0.006 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.485 ± 0.046 | 0.516 ± 0.047 | 0.648 ± 0.043 | +0.031 | +0.163 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.396 ± 0.045 | 0.427 ± 0.075 | 0.382 ± 0.047 | +0.030 | -0.015 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.660 ± 0.012 | 0.628 ± 0.010 | 0.653 ± 0.013 | -0.033 | -0.007 | 0.629 ± 0.011 |

Wins vs control (seed-mean): mean (baseline) 9/12, max 5/12, top-3 glucose days 6/12

### Embedding health (baseline embeddings)

| Cohort | Level | N | Effective rank (PR) | PCs for 90% | PCs for 99% | Dim std min | Dim std median | Dim std max | Max/min std |
|---|---|---|---|---|---|---|---|---|---|
| cgmacros | subjects | 45 | 1.1 | 1 | 3 | 0.0145 | 0.0872 | 0.3165 | 22 |
| cgmacros | days | 533 | 1.4 | 2 | 4 | 0.0260 | 0.1208 | 0.3689 | 14 |
| shanghai | subjects | 112 | 1.2 | 1 | 3 | 0.0192 | 0.1022 | 0.3335 | 17 |
| shanghai | days | 1473 | 1.4 | 2 | 5 | 0.0316 | 0.1365 | 0.4339 | 14 |
| hall | subjects | 57 | 1.1 | 1 | 3 | 0.0075 | 0.0500 | 0.1753 | 23 |
| hall | days | 473 | 1.6 | 2 | 4 | 0.0158 | 0.0879 | 0.2578 | 16 |
| all cohorts | subjects | 214 | 1.1 | 1 | 3 | 0.0203 | 0.1077 | 0.3493 | 17 |
| all cohorts | days | 2479 | 1.4 | 2 | 4 | 0.0334 | 0.1386 | 0.4213 | 13 |

## `models/checkpoints/a3_masktoken_s42/best.pt` (epoch 149)

### Probe, by day-to-subject aggregation

| Cohort | Task | N | mean (baseline) | max | top-3 glucose days | Δ max | Δ top-3 | control |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.768 ± 0.043 | 0.797 ± 0.037 | 0.697 ± 0.049 | +0.029 | -0.070 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.957 ± 0.011 | 0.939 ± 0.017 | 0.935 ± 0.011 | -0.018 | -0.022 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.583 ± 0.038 | 0.753 ± 0.023 | 0.647 ± 0.040 | +0.171 | +0.064 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.864 ± 0.035 | 0.806 ± 0.028 | 0.766 ± 0.064 | -0.059 | -0.099 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.580 ± 0.046 | 0.403 ± 0.038 | 0.486 ± 0.023 | -0.177 | -0.094 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.701 ± 0.037 | 0.622 ± 0.029 | 0.718 ± 0.034 | -0.079 | +0.017 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.178 ± 0.031 | 0.090 ± 0.009 | 0.074 ± 0.008 | -0.088 | -0.104 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.682 ± 0.049 | 0.581 ± 0.048 | 0.640 ± 0.048 | -0.101 | -0.042 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 0.994 ± 0.005 | 0.966 ± 0.010 | 0.989 ± 0.006 | -0.028 | -0.005 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.747 ± 0.025 | 0.666 ± 0.035 | 0.683 ± 0.027 | -0.082 | -0.065 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.501 ± 0.060 | 0.522 ± 0.043 | 0.636 ± 0.045 | +0.021 | +0.135 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.377 ± 0.064 | 0.377 ± 0.049 | 0.340 ± 0.040 | -0.000 | -0.037 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.661 ± 0.008 | 0.627 ± 0.012 | 0.634 ± 0.011 | -0.034 | -0.027 | 0.629 ± 0.011 |

Wins vs control (seed-mean): mean (baseline) 9/12, max 5/12, top-3 glucose days 5/12

### Embedding health (baseline embeddings)

| Cohort | Level | N | Effective rank (PR) | PCs for 90% | PCs for 99% | Dim std min | Dim std median | Dim std max | Max/min std |
|---|---|---|---|---|---|---|---|---|---|
| cgmacros | subjects | 45 | 1.1 | 1 | 2 | 0.0117 | 0.0736 | 0.3389 | 29 |
| cgmacros | days | 533 | 1.3 | 2 | 4 | 0.0207 | 0.0954 | 0.4001 | 19 |
| shanghai | subjects | 112 | 1.1 | 1 | 3 | 0.0116 | 0.0751 | 0.3790 | 33 |
| shanghai | days | 1473 | 1.3 | 2 | 4 | 0.0282 | 0.1084 | 0.4674 | 17 |
| hall | subjects | 57 | 1.1 | 1 | 3 | 0.0078 | 0.0407 | 0.1751 | 22 |
| hall | days | 473 | 1.3 | 2 | 4 | 0.0169 | 0.0688 | 0.2853 | 17 |
| all cohorts | subjects | 214 | 1.1 | 1 | 3 | 0.0121 | 0.0791 | 0.4085 | 34 |
| all cohorts | days | 2479 | 1.3 | 2 | 4 | 0.0283 | 0.1055 | 0.4704 | 17 |

## Reading (added after the run)

- **Cross-check.** The mean-aggregation task means (0.663, 0.660, 0.661) and control (0.629) equal the C=1 arms of `nested_c_probe.md` and the baseline of `regime_pool.md`. Mean aggregation was asserted equal to `eval_harness.embed_subjects` for every subject.
- **The day mean stays best.** Max over days loses 0.025-0.034 on the task mean and top-3 glucose days 0.007-0.027, on all three checkpoints. Wins vs control fall from 9-10/12 to 5/12 (max) and 5-6/12 (top-3).
  - Averaged over checkpoints, max is worse on 11 of 12 tasks; its only gain is CGMacros hyperlipidemia (+0.070).
  - Top-3 is worse on 9 of 12 and gains clearly only on Hall hyperlipidemia (+0.123); the other two gains are within ±0.006.
  - Neither helps the diabetes tasks: CGMacros diabetes -0.017 / -0.036, Hall diabetes -0.073 / -0.065.
- **The embedding is close to one-dimensional.** Participation-ratio effective rank is 1.1-1.3 for subject embeddings and 1.3-1.9 for day embeddings, on every checkpoint and cohort. One principal component carries 90% of subject-level variance, two of day-level, and 2-5 carry 99%.
  - These numbers are not limited by sample size: the day-level rows use 473-2,479 days.
  - Per-dimension SD runs 0.008-0.47, with max/min ratios of 11-34.
  - For comparison, the scoreboard's iteration 3 called 9 dimensions for 99% of variance "partial collapse" (a different model and harness). A3 is more collapsed than that.
- **How this connects to the earlier diagnostics (interpretation, not yet tested):**
  - The dominant direction plausibly is glycemic level: mean glucose is recovered with R² ≥ 0.97 (`proposal1_level_diagnostic.md`).
  - The probe standardizes all 128 dimensions (`eval_harness.py:186`), lifting about 125 near-empty directions to the same scale as the dominant one. That fits three earlier results: C=0.01 matching the control on CGMacros diabetes, PCA pooling not helping, and every pooling variant tying or trailing the control.
  - Yet the baseline still beats the control on 9-10 of 12 tasks (0.661 vs 0.629), so the small directions carry some usable signal beyond level.
  - Not checked here: whether the first principal component is mean glucose, and how the probe scores on the top-k components alone.
- **Implication for training.** A1 removed VICReg (weights 0, 0), the term that kept representations from collapsing. In the old harness, VICReg-on runs had higher rank but scored lower. The collapse question now needs re-testing under the corrected harness, with probe-seed averaging.
