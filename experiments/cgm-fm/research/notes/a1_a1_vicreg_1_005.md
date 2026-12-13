# A1 VICReg rebalance: a1_vicreg_1_005

- Date: 2026-10-16 14:47:19 PDT
- Commit: `f0ed624b23b97b4e439dd05201ec4b9a313f7dc0`
- Branch: `exp/a1-vicreg`
- VICReg weights: variance **1**, covariance **0.05**.
- Device: **MPS**, FP32, no CPU fallback.
- Python: `.venv/bin/python` (same Python 3.11.15 / PyTorch 2.5.1 venv as re-baseline).
- Full **150-epoch** run from scratch; **3,057 subject-days / 266 subjects**, four exact re-baseline shards, batch 128, 23 batches/epoch, `drop_last=True`, no synthetic data.
- Training seed remains unseeded (script default); evaluation seed **0**, same 12-task / three-cohort protocol.
- Saved checkpoint arguments were checked against re-baseline: only run name and the two VICReg weights differ. No code edits for A1.

| Mean PR AUC | Delta vs 0.596 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|
| 0.597 | +0.001 | 4/12 | 0.635 | 1.2930 | 1.9355 | 149 |

Best checkpoint: `models/checkpoints/a1_vicreg_1_005/best.pt`, selected by minimum epoch-average training loss (epoch 149, one-based 150/150). Last checkpoint is epoch 149. R_grad values above are the logged epoch averages for the first and final training epochs, irrespective of best-checkpoint epoch.

## Exact commands and flags

Working directory: `.`.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name a1_vicreg_1_005 \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --ema-momentum 0.997 \
  --vicreg-var-weight 1 \
  --vicreg-cov-weight 0.05 \
  --num-workers 0 \
  --log-every 50 \
  --device mps
```

Evaluation:

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/a1_vicreg_1_005/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out research/notes/a1_a1_vicreg_1_005.md
```

All effective training arguments, including unused defaults:

```json
{
  "shards": [
    "data/processed/big_ideas_lab.npz",
    "data/processed/colas_2019.npz",
    "data/processed/azt1d.npz",
    "data/processed/manchester.npz"
  ],
  "synthetic": false,
  "synthetic_days": 2000,
  "run_name": "a1_vicreg_1_005",
  "epochs": 150,
  "batch_size": 128,
  "lr": 0.0001,
  "weight_decay": 0.01,
  "ema_momentum": 0.997,
  "num_workers": 0,
  "log_every": 50,
  "device": "mps",
  "vicreg_var_weight": 1.0,
  "vicreg_cov_weight": 0.05,
  "init_checkpoint": null
}
```

Evaluation keeps `append=False`, `allow_derived_synthetic=False`, default probe k=5 (Shanghai obesity uses k=4), seed=0, within-fold standardization and balanced logistic regression with max_iter=2000.

## First and final epoch diagnostics

```text
Epoch 000 (4s) | loss 2.0587 (mcr 0.4942 td 0.7913 var 0.7182 [w=0.7182] cov 1.1002 [w=0.0550] | R_grad 1.2930)
Epoch 149 (4s) | loss 0.6192 (mcr 0.2777 td 0.1553 var 0.0397 [w=0.0397] cov 2.9319 [w=0.1466] | R_grad 1.9355)
```

## Per-task evaluation

### CGM-FM eval results -- checkpoint `models/checkpoints/a1_vicreg_1_005/best.pt` (epoch 149)

- **Checkpoint:** `models/checkpoints/a1_vicreg_1_005/best.pt` (epoch 149)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.659 +/- 0.169 | 0.906 +/- 0.087 | no | 5 | [0.833, 0.698, 0.667, 0.756, 0.342] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.932 +/- 0.067 | 0.934 +/- 0.051 | no | 5 | [0.897, 0.818, 1.000, 0.962, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.787 +/- 0.119 | 0.623 +/- 0.091 | yes | 5 | [0.858, 0.811, 0.778, 0.568, 0.917] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.827 +/- 0.118 | 0.708 +/- 0.107 | yes | 5 | [0.950, 0.950, 0.853, 0.723, 0.659] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.426 +/- 0.129 | 0.492 +/- 0.177 | no | 5 | [0.521, 0.467, 0.175, 0.442, 0.525] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.641 +/- 0.127 | 0.613 +/- 0.101 | yes | 5 | [0.449, 0.542, 0.770, 0.675, 0.767] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.070 +/- 0.019 | 0.102 +/- 0.087 | no | 4 | [0.100, 0.059, 0.071, 0.050] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.614 +/- 0.199 | 0.723 +/- 0.141 | no | 5 | [0.461, 0.553, 1.000, 0.466, 0.589] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.923 +/- 0.069 | 0.990 +/- 0.020 | no | 5 | [0.967, 1.000, 0.950, 0.804, 0.893] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.484 +/- 0.088 | 0.749 +/- 0.180 | no | 5 | [0.482, 0.653, 0.457, 0.415, 0.412] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.451 +/- 0.147 | 0.479 +/- 0.099 | no | 5 | [0.390, 0.715, 0.360, 0.296, 0.493] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.352 +/- 0.139 | 0.299 +/- 0.118 | yes | 5 | [0.225, 0.583, 0.333, 0.200, 0.417] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.597** (control: 0.635, prevalence: 0.372, beats control on 4/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

All source and shard hashes match the re-baseline provenance. Leakage guard passed: zero overlap with the three eval cohorts. Task populations, control scores, control folds and k match the re-baseline table exactly. `research/scoreboard.md` is unchanged (SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`).

Training log: `logs/a1_vicreg_1_005.log`. Checkpoints, exact commands, environment and summaries: `models/checkpoints/a1_vicreg_1_005/`. Metrics are rounded to three decimals by the harness; R_grad is rounded to four decimals. No extension run or experiment commit.
