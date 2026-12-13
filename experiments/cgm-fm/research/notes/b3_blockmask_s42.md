# B3 contiguous block masking: b3_blockmask_s42

- Date: 2026-10-16 17:23:32 PDT
- Commit: `8c37b4944fcdbfdf9f2c2eedc4621585264617f5` on `exp/b3-blockmask` (pushed to `origin/exp/b3-blockmask`; `main` untouched). Branch from `exp/a3-masktoken` (`84a4bfb`) plus fast-forward of `exp/seed-support` (`7869daf`, adds `--seed`).
- Code change vs A3 (only): `GlucoFMStyleJEPA.sample_mask()` in `src/cgmfm/model.py`. Uniform random token masking is replaced by contiguous block masking: 3 non-overlapping 4-hour blocks, placed uniformly then rotated by a uniform per-row shift mod 24 (blocks may wrap past midnight), synchronized across streams (both state and event tokens of a masked hour are masked). `MASK_RATIO_RANGE` replaced by `MASK_BLOCKS = 3`, `MASK_BLOCK_HOURS = 4`; module docstring updated. `encode()` unchanged (128-D mean over all 48 tokens, same as A3).
- Masked fraction: **old** random ratio in [0.5, 0.6] per batch, 24-29 of 48 tokens (mean ~55%, ~26.4 tokens); **new** fixed 24 of 48 tokens (50%). Pre-training check of `sample_mask()` on CPU and MPS (50,000 rows each): disjoint keep/mask covering 48, streams synchronized, 12 distinct hours per row, all blocks contiguous on the cycle, per-hour masking frequency 0.495-0.505.
- Device: **MPS**, FP32. Same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1).
- Full **150 epochs** from scratch; same four real shards (266 pretrain subjects), no synthetic data. VICReg **(0,0)**, batch **128**, lr **1e-4**, weight decay **1e-2**, EMA **0.997**, num-workers **0**, log-every **50**, **seed 42** (run header: `seed=42`).
- Saved training arguments match `a3_masktoken` exactly except `run_name` and `seed` (A3: None, B3: 42). Eval seed **0**, three cohorts / 12 tasks.

| Mean PR AUC | Delta vs A3 confirmed 0.679 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|
| 0.651 | -0.028 | 7/12 | 0.635 | 0.0000 | 0.0000 | 145 |

A3 confirmed = mean of `a3_masktoken` (0.677) and `a3_masktoken_rep1` (0.681). Best checkpoint `models/checkpoints/b3_blockmask_s42/best.pt`, lowest epoch-average training loss (0.0425) at epoch **145** (one-based 146/150; epochs 148-149 tie at 0.0425 after rounding but did not improve strictly). Last checkpoint epoch 149.

**Comparison caveats.** Single run. B3 is seeded (42); the two A3 runs were unseeded and differed by 0.004 in mean. One B3 seed does not measure B3's own run-to-run spread, so the -0.028 delta is one sample. Training loss is not comparable across masking schemes (different target sets and fixed vs random mask count).

## Exact commands and flags

Working directory: `.`.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name b3_blockmask_s42 \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --ema-momentum 0.997 \
  --vicreg-var-weight 0 \
  --vicreg-cov-weight 0 \
  --num-workers 0 \
  --log-every 50 \
  --device mps \
  --seed 42
```

Evaluation:

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/b3_blockmask_s42/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/checkpoints/b3_blockmask_s42/raw_eval_report.md
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## First and final epoch diagnostics

```text
Epoch 000 (5s) | loss 1.2927 (mcr 0.4919 td 0.8009 var 0.8854 [w=0.0000] cov 0.0324 [w=0.0000] | R_grad 0.0000)
Epoch 149 (3s) | loss 0.0425 (mcr 0.0239 td 0.0186 var 0.8776 [w=0.0000] cov 0.0245 [w=0.0000] | R_grad 0.0000)
```

## Per-task comparison vs A3

| Cohort | Task | Control | A3 | A3 rep1 | A3 mean | B3 s42 | B3 − A3 mean | B3 beats control? |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.776 | 0.818 | 0.797 | 0.829 | +0.032 | no |
| cgmacros | insulin_resistance | 0.934 | 0.949 | 0.964 | 0.956 | 0.937 | -0.019 | yes |
| cgmacros | hyperlipidemia | 0.623 | 0.756 | 0.737 | 0.746 | 0.571 | -0.175 | no |
| cgmacros | obesity | 0.708 | 0.900 | 0.868 | 0.884 | 0.838 | -0.046 | yes |
| shanghai | hypoglycemia | 0.492 | 0.589 | 0.505 | 0.547 | 0.567 | +0.020 | yes |
| shanghai | hyperlipidemia | 0.613 | 0.649 | 0.673 | 0.661 | 0.708 | +0.047 | yes |
| shanghai | obesity | 0.102 | 0.092 | 0.145 | 0.118 | 0.111 | -0.007 | yes |
| hall | diabetes | 0.723 | 0.687 | 0.748 | 0.718 | 0.739 | +0.021 | yes |
| hall | glucotype_severe | 0.990 | 1.000 | 0.990 | 0.995 | 0.978 | -0.017 | no |
| hall | insulin_resistance | 0.749 | 0.765 | 0.776 | 0.770 | 0.718 | -0.052 | no |
| hall | hyperlipidemia | 0.479 | 0.548 | 0.530 | 0.539 | 0.379 | -0.160 | no |
| hall | obesity | 0.299 | 0.410 | 0.417 | 0.413 | 0.440 | +0.027 | yes |

## Per-task evaluation (raw harness output)

### CGM-FM eval results -- checkpoint `models/checkpoints/b3_blockmask_s42/best.pt` (epoch 145)

- **Checkpoint:** `models/checkpoints/b3_blockmask_s42/best.pt` (epoch 145)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.829 +/- 0.138 | 0.906 +/- 0.087 | no | 5 | [1.000, 0.833, 0.806, 0.589, 0.917] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.937 +/- 0.044 | 0.934 +/- 0.051 | yes | 5 | [0.948, 0.873, 0.897, 0.982, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.571 +/- 0.078 | 0.623 +/- 0.091 | no | 5 | [0.594, 0.472, 0.526, 0.705, 0.560] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.838 +/- 0.090 | 0.708 +/- 0.107 | yes | 5 | [0.812, 0.893, 0.911, 0.903, 0.673] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.567 +/- 0.064 | 0.492 +/- 0.177 | yes | 5 | [0.542, 0.637, 0.490, 0.646, 0.519] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.708 +/- 0.076 | 0.613 +/- 0.101 | yes | 5 | [0.654, 0.679, 0.723, 0.634, 0.849] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.111 +/- 0.064 | 0.102 +/- 0.087 | yes | 4 | [0.143, 0.053, 0.048, 0.200] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.739 +/- 0.148 | 0.723 +/- 0.141 | yes | 5 | [0.566, 0.768, 0.950, 0.579, 0.833] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.978 +/- 0.045 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.887, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.718 +/- 0.117 | 0.749 +/- 0.180 | no | 5 | [0.710, 0.804, 0.830, 0.747, 0.501] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.379 +/- 0.041 | 0.479 +/- 0.099 | no | 5 | [0.326, 0.368, 0.440, 0.408, 0.352] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.440 +/- 0.172 | 0.299 +/- 0.118 | yes | 5 | [0.225, 0.643, 0.250, 0.500, 0.583] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.651** (control: 0.635, prevalence: 0.372, beats control on 7/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

- Leakage check passed: 0 overlap between 3 eval cohorts and 266 subjects in 4 pretrain shards.
- Task populations, k, control PR-AUC and control fold scores identical to A3.
- SHA-256: `src/cgmfm/model.py` `c0cab76d338af4ae963ebe489e18914bce51a1128ee3d838518c3d634ce54d19`; `scripts/pretrain_baseline.py` `74edfcd7ff11478e5b3d8dcd63c5e5cb5e0ac3ced592e1a09fbb2467639477d3`.
- `research/scoreboard.md` unchanged: SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`.
- Logs: `logs/b3_blockmask_s42.log` (train), `logs/b3_blockmask_s42_eval.log` (eval). Checkpoints and raw eval report: `models/checkpoints/b3_blockmask_s42/`.
- Metrics rounded to three decimals by the harness; R_grad rounded to four. No code changes after the B3 commit. Completed the requested run and stopped.
