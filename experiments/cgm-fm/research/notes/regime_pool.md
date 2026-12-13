# Regime-aware pooling diagnostic (Proposal 2, first pass)

- Script: `scripts/diag_regime_pool.py`
- Checkpoints: `models/checkpoints/a3_masktoken/best.pt`, `models/checkpoints/a3_masktoken_rep1/best.pt`, `models/checkpoints/a3_masktoken_s42/best.pt`
- Pretrain shards (leakage guard): `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/azt1d.npz`, `data/processed/manchester.npz`
- Cohorts: cgmacros, shanghai, hall; probe seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; device: mps
- Windows: hours 00-06, 06-12, 12-18, 18-24, each the mean of its state and event tokens.
- PCA: 32 components, fit per checkpoint on every eval-cohort day's windowed vector (unsupervised; it sees test-fold subjects' days).
- Probe: `eval_harness.probe_task` (L2 logistic, C=1, balanced, StratifiedKFold(5)). Baseline pooling asserted equal to `eval_harness.embed_subjects`.
- Cells: PR AUC mean ± SD over probe seeds; the task-mean row averages tasks within each seed first.

## Summary: task-mean PR AUC per checkpoint

| Variant | `a3_masktoken` | `a3_masktoken_rep1` | `a3_masktoken_s42` | Mean |
|---|---|---|---|---|
| baseline (128-D) | 0.663 ± 0.013 | 0.660 ± 0.012 | 0.661 ± 0.008 | 0.661 |
| windowed (512-D) | 0.632 ± 0.017 | 0.628 ± 0.016 | 0.626 ± 0.013 | 0.629 |
| windowed+PCA (32-D) | 0.619 ± 0.009 | 0.617 ± 0.016 | 0.618 ± 0.012 | 0.618 |
| control | 0.629 ± 0.011 | 0.629 ± 0.011 | 0.629 ± 0.011 | 0.629 |

## `models/checkpoints/a3_masktoken/best.pt` (epoch 148)

PCA: 32 components keep 0.998 of the windowed variance (fit on 2479 eval days).

| Cohort | Task | N | baseline (128-D) | windowed (512-D) | windowed+PCA (32-D) | Δ windowed | Δ windowed+PCA | control |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.762 ± 0.058 | 0.732 ± 0.054 | 0.733 ± 0.075 | -0.030 | -0.029 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.953 ± 0.009 | 0.950 ± 0.017 | 0.921 ± 0.014 | -0.003 | -0.031 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.679 ± 0.038 | 0.643 ± 0.031 | 0.770 ± 0.051 | -0.036 | +0.090 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.881 ± 0.029 | 0.826 ± 0.022 | 0.797 ± 0.030 | -0.055 | -0.084 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.540 ± 0.039 | 0.425 ± 0.040 | 0.369 ± 0.031 | -0.115 | -0.171 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.663 ± 0.044 | 0.656 ± 0.019 | 0.674 ± 0.026 | -0.007 | +0.011 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.108 ± 0.015 | 0.196 ± 0.073 | 0.145 ± 0.033 | +0.088 | +0.037 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.713 ± 0.035 | 0.655 ± 0.035 | 0.711 ± 0.035 | -0.058 | -0.002 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 0.996 ± 0.005 | 0.984 ± 0.006 | 0.922 ± 0.030 | -0.012 | -0.074 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.735 ± 0.050 | 0.627 ± 0.057 | 0.634 ± 0.058 | -0.108 | -0.101 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.523 ± 0.060 | 0.550 ± 0.063 | 0.427 ± 0.051 | +0.027 | -0.096 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.397 ± 0.045 | 0.339 ± 0.035 | 0.322 ± 0.085 | -0.058 | -0.075 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.663 ± 0.013 | 0.632 ± 0.017 | 0.619 ± 0.009 | -0.031 | -0.044 | 0.629 ± 0.011 |

Wins vs control (seed-mean): baseline (128-D) 10/12, windowed (512-D) 6/12, windowed+PCA (32-D) 5/12

## `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)

PCA: 32 components keep 0.998 of the windowed variance (fit on 2479 eval days).

| Cohort | Task | N | baseline (128-D) | windowed (512-D) | windowed+PCA (32-D) | Δ windowed | Δ windowed+PCA | control |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.800 ± 0.057 | 0.767 ± 0.072 | 0.789 ± 0.075 | -0.032 | -0.011 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.957 ± 0.012 | 0.944 ± 0.015 | 0.924 ± 0.016 | -0.013 | -0.033 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.684 ± 0.037 | 0.606 ± 0.040 | 0.698 ± 0.059 | -0.077 | +0.014 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.868 ± 0.027 | 0.821 ± 0.036 | 0.758 ± 0.038 | -0.046 | -0.109 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.485 ± 0.043 | 0.419 ± 0.055 | 0.341 ± 0.044 | -0.066 | -0.144 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.694 ± 0.030 | 0.697 ± 0.027 | 0.753 ± 0.022 | +0.003 | +0.059 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.153 ± 0.021 | 0.159 ± 0.059 | 0.174 ± 0.058 | +0.006 | +0.020 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.698 ± 0.050 | 0.645 ± 0.070 | 0.604 ± 0.017 | -0.053 | -0.094 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 0.996 ± 0.005 | 0.984 ± 0.006 | 0.932 ± 0.021 | -0.012 | -0.064 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.710 ± 0.038 | 0.610 ± 0.049 | 0.627 ± 0.048 | -0.100 | -0.083 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.485 ± 0.046 | 0.516 ± 0.048 | 0.474 ± 0.058 | +0.031 | -0.011 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.396 ± 0.045 | 0.373 ± 0.057 | 0.336 ± 0.071 | -0.024 | -0.060 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.660 ± 0.012 | 0.628 ± 0.016 | 0.617 ± 0.016 | -0.032 | -0.043 | 0.629 ± 0.011 |

Wins vs control (seed-mean): baseline (128-D) 9/12, windowed (512-D) 7/12, windowed+PCA (32-D) 5/12

## `models/checkpoints/a3_masktoken_s42/best.pt` (epoch 149)

PCA: 32 components keep 0.998 of the windowed variance (fit on 2479 eval days).

| Cohort | Task | N | baseline (128-D) | windowed (512-D) | windowed+PCA (32-D) | Δ windowed | Δ windowed+PCA | control |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.768 ± 0.043 | 0.752 ± 0.061 | 0.696 ± 0.066 | -0.015 | -0.072 | 0.840 ± 0.041 |
| cgmacros | insulin_resistance | 45 | 0.957 ± 0.011 | 0.938 ± 0.014 | 0.914 ± 0.017 | -0.019 | -0.043 | 0.932 ± 0.013 |
| cgmacros | hyperlipidemia | 45 | 0.583 ± 0.038 | 0.631 ± 0.034 | 0.666 ± 0.023 | +0.049 | +0.084 | 0.576 ± 0.043 |
| cgmacros | obesity | 45 | 0.864 ± 0.035 | 0.807 ± 0.034 | 0.813 ± 0.031 | -0.058 | -0.051 | 0.701 ± 0.034 |
| shanghai | hypoglycemia | 112 | 0.580 ± 0.046 | 0.451 ± 0.038 | 0.395 ± 0.041 | -0.129 | -0.185 | 0.517 ± 0.032 |
| shanghai | hyperlipidemia | 95 | 0.701 ± 0.037 | 0.670 ± 0.021 | 0.672 ± 0.021 | -0.031 | -0.029 | 0.623 ± 0.028 |
| shanghai | obesity | 112 | 0.178 ± 0.031 | 0.168 ± 0.034 | 0.098 ± 0.013 | -0.010 | -0.080 | 0.097 ± 0.027 |
| hall | diabetes | 57 | 0.682 ± 0.049 | 0.630 ± 0.065 | 0.622 ± 0.043 | -0.052 | -0.060 | 0.696 ± 0.037 |
| hall | glucotype_severe | 57 | 0.994 ± 0.005 | 0.985 ± 0.005 | 0.923 ± 0.029 | -0.009 | -0.071 | 0.990 ± 0.009 |
| hall | insulin_resistance | 42 | 0.747 ± 0.025 | 0.620 ± 0.045 | 0.679 ± 0.065 | -0.127 | -0.068 | 0.767 ± 0.027 |
| hall | hyperlipidemia | 56 | 0.501 ± 0.060 | 0.495 ± 0.047 | 0.426 ± 0.044 | -0.006 | -0.075 | 0.469 ± 0.025 |
| hall | obesity | 57 | 0.377 ± 0.064 | 0.366 ± 0.049 | 0.508 ± 0.078 | -0.011 | +0.131 | 0.344 ± 0.063 |
| **all** | **12-task mean** |  | 0.661 ± 0.008 | 0.626 ± 0.013 | 0.618 ± 0.012 | -0.035 | -0.043 | 0.629 ± 0.011 |

Wins vs control (seed-mean): baseline (128-D) 9/12, windowed (512-D) 7/12, windowed+PCA (32-D) 5/12

## Reading (added after the run)

- **Cross-check.** Baseline task means (0.663, 0.660, 0.661) and control (0.629) equal the C=1 arms of `research/notes/nested_c_probe.md`. Baseline pooling was asserted equal to `eval_harness.embed_subjects` for every subject.
- **Windowing makes things worse, consistently.** The 512-D windowed variant loses 0.031-0.035 on the task mean and the 32-D PCA variant 0.042-0.044, on all three checkpoints. Both are larger than the seed SD of the task mean (0.008-0.017). Wins vs control fall from 9-10/12 to 6-7/12 (windowed) and 5/12 (PCA). Averaged over checkpoints, windowing is worse on 10 of 12 tasks. The largest losses are Shanghai hypoglycemia (-0.103) and Hall insulin resistance (-0.112). The only gains, Shanghai obesity +0.028 and Hall hyperlipidemia +0.017, are on the noisiest tasks.
- **Mechanism B (24-hour mean pooling as the bottleneck) is not supported in this form.** Splitting the day into 6-hour windows does not expose usable information the 24-hour mean hides, at least not to a linear probe on 36-90 subjects.
- **Why the PCA arm is worse, not better (hypothesis).** 32 components keep 99.8% of the windowed variance: the 512-D vector is effectively about 32-dimensional. The probe then standardizes every component to unit variance (`eval_harness.py:186`), so the near-zero-variance components get as much weight as the dominant ones. The same could affect the 128-D baseline. That points to the embedding health check (architecture-diagnosis plan, 0e) and to probes that do not standardize, or whiten only the top components.
- **Caveats.** The probe is fixed at C=1, so the 512-D arm also carries a worse p/N ratio; the PCA arm was meant to control for that and did worse still. PCA was fit on all eval days (unsupervised, includes test-fold subjects). Windows are fixed clock hours; finer windows, attention pooling or day-level probing remain untested.
