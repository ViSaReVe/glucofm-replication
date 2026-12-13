# Causal next-patch dynamics (TD) on A3: a3_tdcausal

- Date: 2026-10-17. Branch `exp/td-causal`, worktree `.-td-causal`, cut from `7005b42`. The code change is uncommitted in that worktree. This note lives in the main tree's `research/notes/` so it is easy to open.
- **Change (flag `--td-causal`; off reproduces A3 exactly):** the TD heads now read latents from a separate online encoder pass that sees nothing after hour h.
  - Its tokens come from a **trailing** 2-hour moving average, where A3 uses a centered one.
  - An **hour-causal attention mask** applies (hour h attends to hours ≤ h, both streams).
  - Unchanged: EMA targets, MCR, the full-sequence pass used for VICReg, `encode()`, and the 1:1 MCR:TD weight.
- **Why:** in A3 the TD source latents come from a bidirectional pass over centered-moving-average tokens. Hour h's tokens already contain up to 11 samples of hour h+1, and attention sees all of hour h+1, so "predict the next hour" was partly copying.
- **Pre-training checks** (CPU, random init):
  - Flag off: loss, TD loss and state dict identical to `7005b42`.
  - Flag on: changing raw data after hour h changes TD-pass tokens and latents at hours ≤ h by exactly 0, against 1.5 for the centered A3 tokens. MCR loss is identical to flag off. No new parameters.
- **Training:** A3 config (4 shards, 3,057 subject-days, 150 epochs, batch 128, lr 1e-4, wd 1e-2, EMA 0.997, VICReg (0, 0), MPS) plus `--td-causal`, seeds 42, 0, 1, 2, 3, 4, 5.
  - Each run is paired with the existing `a3_masktoken_s<k>` at the same seed.
  - Logs and checkpoints are in the worktree: `logs/a3_tdcausal_s<k>.log`, `models/checkpoints/a3_tdcausal_s<k>/`.
- **Eval:** `cgmacros shanghai_split hall`, probe seeds 0-9, run from the worktree with `data/` symlinked to the main tree's. A smoke test of `a3_masktoken_s42` from the worktree reproduced the baseline per-task table exactly. The leakage guard passed and 42 Shanghai subjects were kept in all 70 runs. Outputs: worktree `models/eval/a3_tdcausal/`.

## Training losses (epoch 149)

Causal TD loss ends at **0.031-0.038**, about twice A3's TD loss (0.017-0.018), consistent with the next hour no longer being visible. MCR ends slightly lower (0.016-0.018 vs about 0.020).

## Paired results (12-task means average probe seeds 0-9; deltas are TD-causal minus A3 at the same seed)

| Seed | A3 12-task (wins) | TD-causal 12-task (wins) | Δ 12-task | Δ 9 non-Shanghai | Δ 3 Shanghai |
|---|---|---|---|---|---|
| 42 | 0.709 (7/12) | 0.675 (7/12) | -0.034 | -0.009 | -0.111 |
| 0 | 0.705 (8/12) | 0.657 (4/12) | -0.048 | -0.040 | -0.072 |
| 1 | 0.715 (7/12) | 0.695 (6/12) | -0.019 | -0.022 | -0.011 |
| 2 | 0.714 (8/12) | 0.682 (5/12) | -0.032 | -0.020 | -0.070 |
| 3 | 0.698 (8/12) | 0.694 (8/12) | -0.003 | -0.011 | +0.020 |
| 4 | 0.707 (7/12) | 0.662 (5/12) | -0.044 | -0.036 | -0.070 |
| 5 | 0.708 (8/12) | 0.686 (5/12) | -0.021 | -0.049 | +0.060 |

| Tasks | Mean Δ | SD over pairs | SE | 95% CI (t, 6 df) | t | p (t-test) | p (Wilcoxon) | Pairs > 0 |
|---|---|---|---|---|---|---|---|---|
| 12-task | -0.0290 | 0.0156 | 0.0059 | -0.0435 to -0.0145 | -4.90 | 0.003 | 0.016 | 0/7 |
| 9 non-Shanghai | -0.0266 | 0.0153 | 0.0058 | -0.0407 to -0.0125 | -4.61 | 0.004 | 0.016 | 0/7 |
| 3 Shanghai | -0.0362 | 0.0609 | 0.0230 | -0.0926 to +0.0202 | -1.57 | 0.167 | 0.156 | 2/7 |

Arm means: A3 0.708 (0.698-0.715), TD-causal **0.679** (0.657-0.695), control 0.668.

## Per task (means over 7 pairs; uncorrected for 12 comparisons)

| Cohort | Task | N | Control | A3 | TD-causal | Paired Δ | SE | Pairs > 0 |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 0.839 | 0.805 | 0.788 | -0.017 | 0.016 | 2/7 |
| cgmacros | insulin_resistance | 45 | 0.931 | 0.949 | 0.929 | -0.020 | 0.006 | 1/7 |
| cgmacros | hyperlipidemia | 45 | 0.577 | 0.625 | 0.563 | -0.062 | 0.018 | 1/7 |
| cgmacros | obesity | 45 | 0.701 | 0.857 | 0.834 | -0.024 | 0.010 | 1/7 |
| shanghai_split | hypoglycemia | 42 | 0.728 | 0.656 | 0.620 | -0.036 | 0.022 | 2/7 |
| shanghai_split | hyperlipidemia | 37 | 0.764 | 0.725 | 0.639 | -0.086 | 0.019 | 1/7 |
| shanghai_split | obesity | 42 | 0.206 | 0.550 | 0.564 | +0.014 | 0.053 | 4/7 |
| hall | diabetes | 57 | 0.696 | 0.717 | 0.654 | -0.063 | 0.014 | 0/7 |
| hall | glucotype_severe | 57 | 0.990 | 0.995 | 0.996 | +0.001 | 0.001 | 5/7 |
| hall | insulin_resistance | 42 | 0.767 | 0.733 | 0.668 | -0.065 | 0.009 | 0/7 |
| hall | hyperlipidemia | 56 | 0.469 | 0.488 | 0.528 | +0.040 | 0.034 | 4/7 |
| hall | obesity | 57 | 0.344 | 0.393 | 0.364 | -0.029 | 0.015 | 2/7 |

## Embedding rank (CGMacros + Hall subjects, `scripts/diag_rank_gate.py`, worktree `logs/tdcausal_rank.log`)

| Arm | Effective rank | PC1 share |
|---|---|---|
| TD-causal (7 seeds) | 1.03-1.09 | 0.956-0.984 |
| A3 (seeds 42, 0, 1) | 1.09-1.17 | 0.923-0.958 |

## Reading

- **Clear negative.** Making the next-patch objective genuinely predictive lowers the 12-task mean by 0.029 (95% CI -0.044 to -0.015, p = 0.003), and every one of the 7 pairs is lower. On the 9 non-Shanghai tasks it is -0.027 (p = 0.004, 0/7 pairs positive), so it is not a Shanghai artifact.
- **Broad losses, largest on metabolic tasks:** Shanghai hyperlipidemia -0.086, Hall insulin resistance -0.065 (0/7 pairs), Hall diabetes -0.063 (0/7), CGMacros hyperlipidemia -0.062. Only Hall hyperlipidemia (+0.040, 4/7) and the noisy Shanghai obesity (+0.014) move up.
- **The embedding gets a little more collapsed, not less** (PC1 share up to 0.96-0.98).
- **Interpretation (not tested):**
  - With the leak, A3's TD term mostly asked neighbouring-hour latents to be consistent with each other, a smoothing signal that helps a day-level summary.
  - The causal version asks the encoder to forecast the next hour from the past only. That is harder (TD loss doubles) and seems to pull the shared encoder toward short-horizon forecasting features that a 24-hour mean-pooled probe does not use.
  - Either way, A3's leaky TD is not a bug to fix for this benchmark: removing the leak hurts.
- **Not tested:** a smaller TD weight with the causal pass, or a causal TD head that does not share the encoder used by `encode()`.
- **Recommendation:** keep A3 as is (`--td-causal` off). The flag can stay on `exp/td-causal` for reference; nothing here argues for merging it as a default.
