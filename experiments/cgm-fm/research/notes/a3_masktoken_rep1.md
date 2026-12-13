# A3 replication: a3_masktoken_rep1

- Date: 2026-10-16 16:40:09 PDT
- Commit: `84a4bfb765a5d61d999b766ad29d7bc763c8d5c6` on `exp/a3-masktoken` (same code as `a3_masktoken`). No code changes.
- Purpose: second unseeded training run of the exact A3 config, to check whether the A3 gain over A2 survives run-to-run variance.
- Device: **MPS**, FP32. Same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1).
- Full **150 epochs** from scratch; same four real shards (266 pretrain subjects), no synthetic data. VICReg **(0,0)**, batch **128**, lr **1e-4**, weight decay **1e-2**, EMA **0.997**, num-workers **0**, log-every **50**.
- Saved training arguments match `a3_masktoken` exactly except run name (checked from both checkpoints). Training unseeded; eval seed **0**, three cohorts / 12 tasks.

| Mean PR AUC | Delta vs A3 0.677 | Delta vs A2 0.626 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|---|
| 0.681 | +0.004 | +0.055 | 10/12 | 0.635 | 0.0000 | 0.0000 | 147 |

Best checkpoint: `models/checkpoints/a3_masktoken_rep1/best.pt`, selected by lowest epoch-average training loss (0.0435) at epoch **147** (one-based 148/150). Last checkpoint is epoch 149.

Two-run A3 mean: **0.679** (0.677, 0.681), spread 0.004. Both runs beat A2 (0.626) by about +0.05.

## Exact commands and flags

Working directory: `.`.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name a3_masktoken_rep1 \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --ema-momentum 0.997 \
  --vicreg-var-weight 0 \
  --vicreg-cov-weight 0 \
  --num-workers 0 \
  --log-every 50 \
  --device mps
```

Evaluation:

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/a3_masktoken_rep1/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/checkpoints/a3_masktoken_rep1/raw_eval_report.md
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## First and final epoch diagnostics

```text
Epoch 000 (5s) | loss 1.2833 (mcr 0.4960 td 0.7873 var 0.8845 [w=0.0000] cov 0.0352 [w=0.0000] | R_grad 0.0000)
Epoch 149 (4s) | loss 0.0439 (mcr 0.0235 td 0.0204 var 0.8504 [w=0.0000] cov 0.0491 [w=0.0000] | R_grad 0.0000)
```

## Per-task comparison: A2, A3, A3 rep1

| Cohort | Task | Control | A2 | A3 | A3 rep1 | rep1 − A3 | rep1 − A2 | rep1 beats control? |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.829 | 0.776 | 0.818 | +0.042 | -0.011 | no |
| cgmacros | insulin_resistance | 0.934 | 0.985 | 0.949 | 0.964 | +0.015 | -0.021 | yes |
| cgmacros | hyperlipidemia | 0.623 | 0.585 | 0.756 | 0.737 | -0.019 | +0.152 | yes |
| cgmacros | obesity | 0.708 | 0.900 | 0.900 | 0.868 | -0.032 | -0.032 | yes |
| shanghai | hypoglycemia | 0.492 | 0.422 | 0.589 | 0.505 | -0.084 | +0.083 | yes |
| shanghai | hyperlipidemia | 0.613 | 0.702 | 0.649 | 0.673 | +0.024 | -0.029 | yes |
| shanghai | obesity | 0.102 | 0.042 | 0.092 | 0.145 | +0.053 | +0.103 | yes |
| hall | diabetes | 0.723 | 0.599 | 0.687 | 0.748 | +0.061 | +0.149 | yes |
| hall | glucotype_severe | 0.990 | 0.990 | 1.000 | 0.990 | -0.010 | +0.000 | no |
| hall | insulin_resistance | 0.749 | 0.711 | 0.765 | 0.776 | +0.011 | +0.065 | yes |
| hall | hyperlipidemia | 0.479 | 0.448 | 0.548 | 0.530 | -0.018 | +0.082 | yes |
| hall | obesity | 0.299 | 0.299 | 0.410 | 0.417 | +0.007 | +0.118 | yes |

## Per-task evaluation (rep1, raw harness output)

### CGM-FM eval results -- checkpoint `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)

- **Checkpoint:** `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.818 +/- 0.177 | 0.906 +/- 0.087 | no | 5 | [1.000, 0.833, 0.533, 0.722, 1.000] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.964 +/- 0.015 | 0.934 +/- 0.051 | yes | 5 | [0.948, 0.948, 0.958, 0.982, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.737 +/- 0.099 | 0.623 +/- 0.091 | yes | 5 | [0.598, 0.679, 0.778, 0.736, 0.893] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.868 +/- 0.091 | 0.708 +/- 0.107 | yes | 5 | [0.830, 0.950, 1.000, 0.768, 0.789] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.505 +/- 0.083 | 0.492 +/- 0.177 | yes | 5 | [0.363, 0.539, 0.476, 0.611, 0.535] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.673 +/- 0.110 | 0.613 +/- 0.101 | yes | 5 | [0.474, 0.671, 0.761, 0.674, 0.786] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.145 +/- 0.034 | 0.102 +/- 0.087 | yes | 4 | [0.125, 0.200, 0.111, 0.143] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.748 +/- 0.135 | 0.723 +/- 0.141 | yes | 5 | [0.600, 0.692, 1.000, 0.747, 0.700] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.990 +/- 0.020 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.950, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.776 +/- 0.189 | 0.749 +/- 0.180 | yes | 5 | [0.950, 1.000, 0.685, 0.768, 0.476] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.530 +/- 0.172 | 0.479 +/- 0.099 | yes | 5 | [0.854, 0.353, 0.525, 0.475, 0.440] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.417 +/- 0.192 | 0.299 +/- 0.118 | yes | 5 | [0.267, 0.583, 0.200, 0.333, 0.700] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.681** (control: 0.635, prevalence: 0.372, beats control on 10/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

- Leakage check passed: 0 overlap between 3 eval cohorts and 266 subjects in 4 pretrain shards.
- Task populations, k, control PR-AUC and control fold scores identical to `a3_masktoken` and A2.
- `src/cgmfm/model.py` SHA-256 `cf8f64bc06590f6093d9e1b07e0bab7b183374978950c86f6a3dd8d0f4514b66` (unchanged from `a3_masktoken`).
- `research/scoreboard.md` unchanged: SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`.
- Logs: `logs/a3_masktoken_rep1.log` (train), `logs/a3_masktoken_rep1_eval.log` (eval). Checkpoints and raw eval report: `models/checkpoints/a3_masktoken_rep1/`.
- Metrics rounded to three decimals by the harness; R_grad rounded to four. Completed the requested run and stopped.
