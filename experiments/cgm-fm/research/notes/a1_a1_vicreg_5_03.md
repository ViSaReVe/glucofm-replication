# A1 VICReg rebalance: a1_vicreg_5_03

- Date: 2026-10-16 14:47:19 PDT
- Commit: `f0ed624b23b97b4e439dd05201ec4b9a313f7dc0`
- Branch: `exp/a1-vicreg`
- VICReg weights: variance **5**, covariance **0.3**.
- Device: **MPS**, FP32, no CPU fallback.
- Python: `.venv/bin/python` (same Python 3.11.15 / PyTorch 2.5.1 venv as re-baseline).
- Full **150-epoch** run from scratch; **3,057 subject-days / 266 subjects**, four exact re-baseline shards, batch 128, 23 batches/epoch, `drop_last=True`, no synthetic data.
- Training seed remains unseeded (script default); evaluation seed **0**, same 12-task / three-cohort protocol.
- Saved checkpoint arguments were checked against re-baseline: only run name and the two VICReg weights differ. No code edits for A1.

| Mean PR AUC | Delta vs 0.596 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|
| 0.603 | +0.007 | 5/12 | 0.635 | 5.4924 | 9.3615 | 149 |

Best checkpoint: `models/checkpoints/a1_vicreg_5_03/best.pt`, selected by minimum epoch-average training loss (epoch 149, one-based 150/150). Last checkpoint is epoch 149. R_grad values above are the logged epoch averages for the first and final training epochs, irrespective of best-checkpoint epoch.

## Exact commands and flags

Working directory: `.`.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name a1_vicreg_5_03 \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --ema-momentum 0.997 \
  --vicreg-var-weight 5 \
  --vicreg-cov-weight 0.3 \
  --num-workers 0 \
  --log-every 50 \
  --device mps
```

Evaluation:

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/a1_vicreg_5_03/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out research/notes/a1_a1_vicreg_5_03.md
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
  "run_name": "a1_vicreg_5_03",
  "epochs": 150,
  "batch_size": 128,
  "lr": 0.0001,
  "weight_decay": 0.01,
  "ema_momentum": 0.997,
  "num_workers": 0,
  "log_every": 50,
  "device": "mps",
  "vicreg_var_weight": 5.0,
  "vicreg_cov_weight": 0.3,
  "init_checkpoint": null
}
```

Evaluation keeps `append=False`, `allow_derived_synthetic=False`, default probe k=5 (Shanghai obesity uses k=4), seed=0, within-fold standardization and balanced logistic regression with max_iter=2000.

## First and final epoch diagnostics

```text
Epoch 000 (5s) | loss 5.2167 (mcr 0.4981 td 0.8147 var 0.7205 [w=3.6025] cov 1.0047 [w=0.3014] | R_grad 5.4924)
Epoch 149 (3s) | loss 1.8531 (mcr 0.4691 td 0.8009 var 0.0220 [w=0.1099] cov 1.5774 [w=0.4732] | R_grad 9.3615)
```

## Per-task evaluation

### CGM-FM eval results -- checkpoint `models/checkpoints/a1_vicreg_5_03/best.pt` (epoch 149)

- **Checkpoint:** `models/checkpoints/a1_vicreg_5_03/best.pt` (epoch 149)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.611 +/- 0.116 | 0.906 +/- 0.087 | no | 5 | [0.417, 0.778, 0.633, 0.639, 0.589] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.912 +/- 0.073 | 0.934 +/- 0.051 | no | 5 | [0.836, 0.818, 0.976, 1.000, 0.933] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.744 +/- 0.201 | 0.623 +/- 0.091 | yes | 5 | [0.810, 1.000, 0.871, 0.433, 0.604] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.787 +/- 0.129 | 0.708 +/- 0.107 | yes | 5 | [0.812, 1.000, 0.759, 0.596, 0.768] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.424 +/- 0.201 | 0.492 +/- 0.177 | no | 5 | [0.371, 0.391, 0.137, 0.455, 0.764] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.624 +/- 0.129 | 0.613 +/- 0.101 | yes | 5 | [0.432, 0.719, 0.517, 0.777, 0.673] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.138 +/- 0.116 | 0.102 +/- 0.087 | yes | 4 | [0.333, 0.067, 0.111, 0.040] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.567 +/- 0.201 | 0.723 +/- 0.141 | no | 5 | [0.364, 0.483, 0.917, 0.415, 0.656] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.968 +/- 0.044 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.950, 0.887] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.650 +/- 0.118 | 0.749 +/- 0.180 | no | 5 | [0.525, 0.768, 0.582, 0.817, 0.560] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.436 +/- 0.078 | 0.479 +/- 0.099 | no | 5 | [0.408, 0.412, 0.526, 0.317, 0.518] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.379 +/- 0.238 | 0.299 +/- 0.118 | yes | 5 | [0.267, 0.393, 0.200, 0.200, 0.833] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.603** (control: 0.635, prevalence: 0.372, beats control on 5/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

All source and shard hashes match the re-baseline provenance. Leakage guard passed: zero overlap with the three eval cohorts. Task populations, control scores, control folds and k match the re-baseline table exactly. `research/scoreboard.md` is unchanged (SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`).

Training log: `logs/a1_vicreg_5_03.log`. Checkpoints, exact commands, environment and summaries: `models/checkpoints/a1_vicreg_5_03/`. Metrics are rounded to three decimals by the harness; R_grad is rounded to four decimals. No extension run or experiment commit.
