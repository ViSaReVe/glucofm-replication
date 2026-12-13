# Why does T2D pretraining raise Hall obesity?

- Date: 2026-10-17. Eval-only on frozen checkpoints, no training.
- Script: `scripts/diag_hall_obesity.py` (new, uncommitted). Raw output: `research/notes/hall_obesity_mechanism_raw.md`; log `logs/diag_hall_obesity.log`. The leakage guard passed.
- Checkpoints: the seed-42 pair `models/checkpoints/a3_masktoken_s42/best.pt` (A3, 4 shards) and `models/checkpoints/a3_t2d_s42/best.pt` (A3 + Shanghai T2D shard). The level-vs-components check (§3) and the rank check (§4) use all 7 pairs (seeds 42, 0, 1, 2, 3, 4, 5).
- Task: Hall obesity = BMI ≥ 30 (`eval_harness.load_hall_labels`): **57 subjects, 8 positives**. Probe: harness probe (StandardScaler + L2 logistic, C=1, balanced), probe seeds 0-9.

## 0. Size of the effect being explained

- The +0.051 figure came from the first three pairs. Over 7 pairs, Hall obesity's paired gain is **+0.032 ± 0.016 SE, positive in 5/7** (`a3_t2d_pretrain.md`). That is one of 12 uncorrected comparisons.
- In the seed-42 pair: A3 0.377 ± 0.064 vs T2D 0.431 ± 0.064 over probe seeds (+0.054). Control 0.344.
- With 8 positives, every number below is fragile. Treat the findings as directions to test, not conclusions.

## 1. Which directions separate obese from non-obese subjects (seed-42 pair)

The two models' dimensions do not correspond (separate training runs), so dimensions are compared within each model, then across models after alignment.

- **Within each model:** the 5 dimensions with the largest obese-vs-not effect size (|Cohen's d| 0.68-1.04) all correlate first with **mean glucose** (Spearman ρ up to 0.78-0.85), then with BMI (ρ 0.45-0.57), A1C, SSPG and age (ρ about 0.4-0.5). Weight correlates weakly (ρ ≤ 0.30). The discriminating dimensions are glycemia-correlated directions, not body-size-specific ones. That fits obesity in Hall going with higher glucose and insulin resistance.
- **Across models** (orthogonal Procrustes, T2D mapped onto A3 over all 214 eval subjects; alignment R² 0.90): the directions whose effect size changes most are A3-space dimensions 45 and 17. Their |d| rises from about 0.1 in A3 to 0.84-1.10 in T2D. In A3 they correlate with mean glucose (ρ -0.78 / +0.74) **and with glucose SD (ρ -0.61 / +0.63)**, more strongly than the top A3 discriminators do with SD (≤ 0.48).
- The T2D model therefore separates obese subjects along level-and-variability directions that A3 encodes but does not use for this split.
- **Caveat:** these are the top 5 of 128 dimensions picked by effect size on 8 positives, so expect selection bias in the d values.

## 2. Is the gain just better-calibrated level? No

| Input to the probe (seed-42 pair) | A3 | T2D |
|---|---|---|
| PC1 only | 0.355 | 0.353 |
| PC2-5 | 0.334 | 0.372 |
| PC2-10 | 0.268 | 0.362 |
| raw 128-D (harness) | 0.377 | 0.431 |

- PC1 is glucose level in both models: R² 0.84 with Hall mean glucose, 0.18 with BMI, for both.
- **PC1 alone gives the same score in both models.** The gain appears only once the smaller components are included.
- The out-of-fold probe score correlates with clinical features about equally in both models (ρ with BMI 0.29 / 0.31, mean glucose 0.57 / 0.54). The T2D probe ranks subjects better without tracking BMI more directly at the score level.

## 3. The same holds across all 7 pairs

Δ Hall obesity PR AUC (T2D − A3) by probe input:

| Input | Mean Δ over 7 pairs | Pairs > 0 |
|---|---|---|
| PC1 only (level) | **+0.001** (all pairs within ±0.009) | 4/7 |
| PC1-2 | +0.006 | 5/7 |
| **PC2-5** | **+0.041** | **6/7** |
| PC2-10 | +0.029 | 5/7 |
| PC1-10 | +0.023 | 4/7 |
| raw 128-D | +0.032 | 5/7 |

The gain lives in PCs 2-5, the smaller components. The level direction carries none of it, in any pair.

## 4. Structural change behind it: T2D pretraining makes the embedding less collapsed

Subject-level spectrum on CGMacros + Hall subjects (`scripts/diag_rank_gate.py`, log `logs/hall_obesity_rank.log`):

| Arm | Effective rank (participation ratio), 7 checkpoints | PC1 share of variance |
|---|---|---|
| A3 (seeds 42, 0, 1, 2, 3, 4, 5) | 1.06-1.18 | 0.918-0.969 |
| A3 + T2D (same seeds) | **1.54-1.82** | **0.713-0.786** |

- **Every T2D checkpoint is less dominated by PC1 than every A3 checkpoint.** There is no overlap between the two ranges.
- In the seed-42 pair, PC2 grows from 3.5% to 11.5% of variance and PC3 from 0.6% to 9.1%. PC2 also changes meaning: R² with mean glucose falls from 0.68 (A3, where it partly duplicates level) to 0.22 (T2D).
- Adding about 900 days of T2D CGM, with higher and more variable glucose, appears to make the encoder spend variance on non-level directions. Hall obesity is the task that reads them most clearly.
- This is the clearest effect of T2D pretraining found so far. It is a change in representation geometry, measured on all 14 checkpoints, rather than a significant change in the 12-task mean.

## 5. What this does and does not show

- **Shows:** the Hall obesity gain does not come from glucose level (PC1). It sits in the smaller principal components, which T2D pretraining enlarges consistently.
- **Does not show:**
  - What those components encode clinically beyond correlates of mean and SD glucose. With 8 positives, a BMI-specific signal cannot be told apart from an insulin-resistance or variability one.
  - Whether the effect on Hall obesity is real at all after correction for 12 tasks.
- **Cheap next checks (eval-only, not run):**
  - Repeat §3 for the other tasks that gained in 7/7 pairs (CGMacros hyperlipidemia and insulin resistance), to see if they also live in PCs 2-5.
  - Correlate T2D PCs 2-5 with the full Hall clinical table (SSPG, MAGE, MODD, CONGA-like indices) to name them.
