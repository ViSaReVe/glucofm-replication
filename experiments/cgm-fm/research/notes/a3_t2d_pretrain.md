# A3 + Shanghai T2D pretraining (70/30 split): a3_t2d

- Date: 2026-10-16/17. Code: `exp/synth-augment` at `6636d33` (A3 model code, `--seed`, split-aware leakage guard). Split `research/splits/shanghai_t2dm_v1.json` (SHA-256 `9e47d101…4e63`). No code changes for this run.
- **T2D arm:** the A3 config on 5 shards, the original 4 (3,057 subject-days) plus `shanghai_t2dm_pretrain` (70 T2DM subjects, 906 days, SHA-256 `13b56904…86e0`), so n_days 3,963. 150 epochs, batch 128, lr 1e-4, weight decay 1e-2, EMA 0.997, VICReg (0, 0), num-workers 0, MPS.
- **Pairing:** `a3_masktoken` and `a3_masktoken_rep1` were trained unseeded and cannot be paired by seed. So the T2D arm uses seeds 42, 0 and 1, each paired with an A3 run at the same seed: the existing `a3_masktoken_s42`, plus two new controls `a3_masktoken_s0` and `a3_masktoken_s1` (same A3 config, 4 shards).
- **Eval:** `cgmacros shanghai_split hall`, probe seeds 0-9. The guard passed on all 50 new runs: T2D checkpoints checked against all 5 pretrain shards, with split hash consistency. Every run kept 42 Shanghai subjects. Pairs are compared at matched probe seeds, so each pair shares the same folds.

| Run | Seed | Shards | n_days | Best loss | Log |
|---|---|---|---|---|---|
| a3_t2d_s42 | 42 | 5 | 3,963 | 0.0348 | `logs/a3_t2d_s42.log` |
| a3_t2d_s0 | 0 | 5 | 3,963 | 0.0343 | `logs/a3_t2d_s0.log` |
| a3_t2d_s1 | 1 | 5 | 3,963 | 0.0336 | `logs/a3_t2d_s1.log` |
| a3_masktoken_s0 | 0 | 4 | 3,057 | 0.0382 | `logs/a3_masktoken_s0.log` |
| a3_masktoken_s1 | 1 | 4 | 3,057 | 0.0376 | `logs/a3_masktoken_s1.log` |

Raw reports and logs: `models/eval/a3_t2d_pretrain/<run>_seed<k>.{md,log}` (A3 unseeded and s42 runs: `models/eval/shanghai_split_baseline/`).

## Per checkpoint (mean ± SD over probe seeds 0-9)

| Checkpoint | Arm | 12-task mean | 9 non-Shanghai tasks | 3 Shanghai tasks | Wins vs control (seed-mean) |
|---|---|---|---|---|---|
| `a3_masktoken` | A3 (4 shards) | 0.701 ± 0.011 | 0.738 ± 0.017 | 0.591 ± 0.034 | 8/12 |
| `a3_masktoken_rep1` | A3 (4 shards) | 0.709 ± 0.010 | 0.733 ± 0.015 | 0.638 ± 0.023 | 8/12 |
| `a3_masktoken_s42` | A3 (4 shards) | 0.709 ± 0.011 | 0.719 ± 0.009 | 0.678 ± 0.025 | 7/12 |
| `a3_masktoken_s0` | A3 (4 shards) | 0.705 ± 0.014 | 0.725 ± 0.011 | 0.646 ± 0.048 | 8/12 |
| `a3_masktoken_s1` | A3 (4 shards) | 0.715 ± 0.018 | 0.732 ± 0.016 | 0.664 ± 0.041 | 7/12 |
| `a3_t2d_s42` | T2D (5 shards) | 0.722 ± 0.014 | 0.735 ± 0.012 | 0.686 ± 0.028 | 7/12 |
| `a3_t2d_s0` | T2D (5 shards) | 0.724 ± 0.013 | 0.740 ± 0.014 | 0.675 ± 0.029 | 7/12 |
| `a3_t2d_s1` | T2D (5 shards) | 0.714 ± 0.013 | 0.729 ± 0.016 | 0.668 ± 0.036 | 6/12 |
| control | | 0.668 ± 0.011 | 0.702 ± 0.012 | 0.566 ± 0.024 | |

## Paired deltas (T2D minus A3 at the same training seed; mean ± SD over probe seeds)

| Training seed | Pair | 12-task | 9 non-Shanghai | 3 Shanghai |
|---|---|---|---|---|
| 42 | `a3_t2d_s42` vs `a3_masktoken_s42` | +0.014 ± 0.010 | +0.016 ± 0.011 | +0.007 ± 0.013 |
| 0 | `a3_t2d_s0` vs `a3_masktoken_s0` | +0.019 ± 0.017 | +0.016 ± 0.008 | +0.029 ± 0.048 |
| 1 | `a3_t2d_s1` vs `a3_masktoken_s1` | -0.001 ± 0.013 | -0.003 ± 0.008 | +0.003 ± 0.035 |
| **mean over 3 pairs** | | **+0.011** (pairs -0.001 to +0.019) | **+0.010** (pairs -0.003 to +0.016) | **+0.013** (pairs +0.003 to +0.029) |

**Against the 0.706 baseline** (three-checkpoint A3 mean from `shanghai_split_baseline.md`): the T2D arm's three-run mean is **0.720 (+0.014)**. On the 9 non-Shanghai tasks it is 0.735 against A3's 0.730.

**Paired, over the three training seeds:** +0.011 on the 12-task mean (pairs +0.014, +0.019, -0.001; SE 0.006, t = 1.78 with 2 df) and +0.010 on the 9 non-Shanghai tasks (pairs +0.016, +0.016, -0.003; SE 0.006). Five A3 runs span 0.701-0.715 on the 12-task mean (mean 0.708).

## Per task: A3 vs T2D, means over the three seed pairs

| Cohort | Task | N | Control | A3 (s42, s0, s1) | T2D (s42, s0, s1) | Paired delta | Pair range | Pairs > 0 |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.839 | 0.807 | 0.814 | +0.006 | -0.035 to +0.047 | 2/3 |
| cgmacros | insulin_resistance | 45 | 0.931 | 0.943 | 0.949 | +0.006 | +0.001 to +0.013 | 3/3 |
| cgmacros | hyperlipidemia | 45 | 0.577 | 0.611 | 0.636 | +0.025 | +0.002 to +0.038 | 3/3 |
| cgmacros | obesity | 45 | 0.701 | 0.852 | 0.861 | +0.009 | +0.007 to +0.011 | 3/3 |
| shanghai_split | hypoglycemia | 42 | 0.728 | 0.691 | 0.706 | +0.015 | -0.020 to +0.042 | 2/3 |
| shanghai_split | hyperlipidemia | 37 | 0.764 | 0.725 | 0.735 | +0.010 | -0.018 to +0.031 | 2/3 |
| shanghai_split | obesity | 42 | 0.206 | 0.573 | 0.588 | +0.015 | -0.049 to +0.126 | 1/3 |
| hall | diabetes | 57 | 0.696 | 0.714 | 0.690 | -0.024 | -0.058 to +0.003 | 1/3 |
| hall | glucotype_severe | 57 | 0.990 | 0.996 | 0.989 | -0.007 | -0.010 to -0.005 | 0/3 |
| hall | insulin_resistance | 42 | 0.767 | 0.732 | 0.740 | +0.008 | -0.023 to +0.044 | 2/3 |
| hall | hyperlipidemia | 56 | 0.469 | 0.481 | 0.494 | +0.013 | +0.008 to +0.019 | 3/3 |
| hall | obesity | 57 | 0.344 | 0.389 | 0.440 | +0.051 | +0.006 to +0.092 | 3/3 |

## Reading

- **Small, consistent-leaning gain; not established.** T2D pretraining improves the 12-task mean in two of three seed pairs (+0.014, +0.019) and is flat in the third (-0.001). The paired mean +0.011 is about 1.8 standard errors with only 3 pairs, so not significant. It is also below the 0.014 spread among five A3 runs.
- **The gain is not only same-site.** It shows up as much on the 9 non-Shanghai tasks (+0.010 paired) as on the 3 Shanghai tasks (+0.013, much noisier). Pretraining on Shanghai T2D subjects did not just help the held-out Shanghai subjects.
- **Where it helps, and where it doesn't:**
  - **Gains in all three pairs:** CGMacros insulin resistance, hyperlipidemia and obesity; Hall hyperlipidemia; Hall obesity (+0.051, the largest).
  - **Diabetes tasks did not improve:** CGMacros diabetes +0.006 (2/3 pairs), Hall diabetes -0.024 (1/3). Hall glucotype is at ceiling (0/3, -0.007). The expected payoff of T2D data on diabetes detection is not visible yet.
  - **Shanghai tasks:** obesity (4 positives) ranges -0.049 to +0.126 across pairs; hypoglycemia and hyperlipidemia are +0.015 and +0.010 with mixed signs.
- **What would settle it:** 3-4 more seed pairs (each pair about 25 minutes of training plus 20 evals), to bring the paired SE to about 0.004. With 3 pairs, a true +0.010 effect cannot be told apart from zero.

---

# Update (2026-10-17): seven seed pairs

Four more pairs at fresh seeds 2, 3, 4 and 5, with the same configs and eval protocol as above. A3 is `a3_masktoken_s<k>` (4 shards, 3,057 days); A3+T2D is `a3_t2d_s<k>` (5 shards, 3,963 days). Each run gets 10 probe seeds on `cgmacros shanghai_split hall`. All 8 trainings finished (logs `logs/a3_masktoken_s{2..5}.log`, `logs/a3_t2d_s{2..5}.log`). All 80 evals passed the leakage guard and kept 42 Shanghai subjects (`models/eval/a3_t2d_pretrain/`). Combined with seeds 42, 0 and 1, that makes 7 pairs.

## Per pair (12-task means are averages over probe seeds 0-9; deltas are T2D minus A3 at the same seed, paired by probe seed)

| Training seed | A3 12-task | T2D 12-task | Δ 12-task | Δ 9 non-Shanghai | Δ 3 Shanghai |
|---|---|---|---|---|---|
| 42 | 0.709 | 0.722 | +0.014 | +0.016 | +0.007 |
| 0 | 0.705 | 0.724 | +0.019 | +0.016 | +0.029 |
| 1 | 0.715 | 0.714 | -0.001 | -0.003 | +0.003 |
| 2 | 0.714 | 0.696 | -0.018 | -0.004 | -0.060 |
| 3 | 0.698 | 0.704 | +0.006 | +0.007 | +0.006 |
| 4 | 0.707 | 0.715 | +0.009 | +0.012 | -0.002 |
| 5 | 0.708 | 0.708 | +0.000 | +0.004 | -0.009 |

## Mean paired delta over 7 pairs

| Tasks | Mean Δ | SD over pairs | SE | 95% CI (t, 6 df) | t | p (t-test) | p (Wilcoxon) | Pairs > 0 |
|---|---|---|---|---|---|---|---|---|
| 12-task | +0.0042 | 0.0122 | 0.0046 | -0.0071 to +0.0154 | 0.91 | 0.399 | 0.375 | 5/7 |
| 9 non-Shanghai | +0.0068 | 0.0083 | 0.0031 | -0.0009 to +0.0144 | 2.16 | 0.074 | 0.109 | 5/7 |
| 3 Shanghai | -0.0036 | 0.0277 | 0.0105 | -0.0292 to +0.0220 | -0.34 | 0.742 | 0.938 | 4/7 |

Arm means over 7 seeds: A3 0.708 (0.698-0.715), A3+T2D 0.712 (0.696-0.724) on 12 tasks; 0.729 vs 0.736 on the 9 non-Shanghai tasks. Control: 0.668 (12 tasks), 0.702 (9 tasks).

## Per task (means over 7 pairs; uncorrected for 12 comparisons)

| Cohort | Task | N | Control | A3 | A3+T2D | Paired Δ | SE | Pairs > 0 |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.839 | 0.805 | 0.812 | +0.007 | 0.011 | 4/7 |
| cgmacros | insulin_resistance | 45 | 0.931 | 0.949 | 0.956 | +0.007 | 0.002 | 7/7 |
| cgmacros | hyperlipidemia | 45 | 0.577 | 0.625 | 0.649 | +0.024 | 0.005 | 7/7 |
| cgmacros | obesity | 45 | 0.701 | 0.857 | 0.867 | +0.009 | 0.004 | 6/7 |
| shanghai_split | hypoglycemia | 42 | 0.728 | 0.656 | 0.669 | +0.013 | 0.011 | 4/7 |
| shanghai_split | hyperlipidemia | 37 | 0.764 | 0.725 | 0.714 | -0.011 | 0.013 | 3/7 |
| shanghai_split | obesity | 42 | 0.206 | 0.550 | 0.538 | -0.012 | 0.033 | 4/7 |
| hall | diabetes | 57 | 0.696 | 0.717 | 0.694 | -0.023 | 0.014 | 2/7 |
| hall | glucotype_severe | 57 | 0.990 | 0.995 | 0.988 | -0.007 | 0.001 | 0/7 |
| hall | insulin_resistance | 42 | 0.767 | 0.733 | 0.736 | +0.003 | 0.009 | 4/7 |
| hall | hyperlipidemia | 56 | 0.469 | 0.488 | 0.494 | +0.006 | 0.006 | 5/7 |
| hall | obesity | 57 | 0.344 | 0.393 | 0.425 | +0.032 | 0.016 | 5/7 |

## Reading (supersedes the three-pair reading above)

- **The three-pair gain did not hold up.** With seven pairs the 12-task paired delta is +0.004 (95% CI -0.007 to +0.015, p = 0.40). The first three pairs (+0.011) were on the high side: the four new pairs are -0.018, +0.006, +0.009 and +0.000. Shanghai T2D pretraining at this scale (906 days) does not measurably move the 12-task mean.
- **Non-Shanghai versus Shanghai.**
  - **The 9 non-Shanghai tasks lean positive:** +0.007, CI -0.001 to +0.014, p = 0.07, 5/7 pairs. Suggestive, not significant.
  - **The 3 Shanghai tasks show nothing:** -0.004, CI -0.029 to +0.022, with one pair at -0.060 (seed 2).
  - So same-site transfer did not help the held-out Shanghai subjects, and the small lean comes from the other cohorts.
- **Consistent per-task patterns:**
  - **CGMacros hyperlipidemia** +0.024 (7/7 pairs) and **CGMacros insulin resistance** +0.007 (7/7). These are the only tasks positive in every pair.
  - **CGMacros obesity** +0.009 (6/7) and **Hall obesity** +0.032 (5/7).
  - **Hall glucotype** -0.007 in all 7 pairs. It sits at ceiling (0.995 vs 0.988), so a very small loss.
  - **Hall diabetes** -0.023 (2/7 pairs positive).
  - None of these is corrected for 12 comparisons.
- **Diabetes detection does not benefit.** CGMacros diabetes +0.007 (4/7) stays below the control (0.812 vs 0.839), and Hall diabetes moves down.
- **Run-to-run noise for this setup is now well measured.** Seven A3 runs span 0.698-0.715 on the 12-task mean, with a paired-delta SD of 0.012 between arms.
