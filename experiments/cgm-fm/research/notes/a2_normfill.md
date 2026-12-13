# A2 normalize-before-fill: a2_normfill

- Date: 2026-10-16 15:51:52 PDT
- Commit: `d95d40ac0139c7c99deeac9160eaf0a1d6c6ac5d` (pushed to `origin/exp/a2-normfill`).
- Branch: `exp/a2-normfill`, created from `exp/a1-vicreg`.
- Code change: training and eval normalize observed glucose first, then put missing slots at **0.0** in normalized space instead of **-3.0**. No changes to `src/cgmfm/model.py` or the training script.
- Device: **MPS**, FP32, no CPU fallback. Same `.venv/bin/python` environment as re-baseline and A1 (Python 3.11.15 / PyTorch 2.5.1).
- Full **150 epochs** from scratch; **3,057 subject-days / 266 subjects**, four identical real shards, no synthetic data. VICReg **(0,0)**, batch **128**, lr **1e-4**, weight decay **1e-2**, EMA **0.997**, num-workers **0**, log-every **50**.
- Saved training arguments match A1 winner `a1_vicreg_0_0` exactly except run name. Training remains unseeded (script default); eval seed **0**, three cohorts / 12 tasks.

| Mean PR AUC | Delta vs A1 winner 0.631 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|
| 0.626 | -0.005 | 4/12 | 0.635 | 0.0000 | 0.0000 | 147 |

Best checkpoint: `models/checkpoints/a2_normfill/best.pt`, selected by lowest epoch-average training loss at epoch **147** (one-based **148/150**). Last checkpoint is epoch 149. R_grad values are the first and final logged epoch averages. Completed the requested run and stopped; no extension.

## Exact commands and flags

Working directory: `.`.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name a2_normfill \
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
  --checkpoint models/checkpoints/a2_normfill/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out research/notes/a2_normfill.md
```

All effective saved training arguments, including unused defaults:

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
  "run_name": "a2_normfill",
  "epochs": 150,
  "batch_size": 128,
  "lr": 0.0001,
  "weight_decay": 0.01,
  "ema_momentum": 0.997,
  "num_workers": 0,
  "log_every": 50,
  "device": "mps",
  "vicreg_var_weight": 0.0,
  "vicreg_cov_weight": 0.0,
  "init_checkpoint": null
}
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## First and final epoch diagnostics

```text
Epoch 000 (5s) | loss 1.2869 (mcr 0.5075 td 0.7794 var 0.8890 [w=0.0000] cov 0.0148 [w=0.0000] | R_grad 0.0000)
Epoch 149 (3s) | loss 0.0650 (mcr 0.0331 td 0.0320 var 0.8162 [w=0.0000] cov 0.0559 [w=0.0000] | R_grad 0.0000)
```

## Per-task evaluation

### CGM-FM eval results -- checkpoint `models/checkpoints/a2_normfill/best.pt` (epoch 147)

- **Checkpoint:** `models/checkpoints/a2_normfill/best.pt` (epoch 147)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.829 +/- 0.140 | 0.906 +/- 0.087 | no | 5 | [0.583, 0.917, 0.833, 0.810, 1.000] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.985 +/- 0.013 | 0.934 +/- 0.051 | yes | 5 | [0.976, 1.000, 1.000, 0.968, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.585 +/- 0.115 | 0.623 +/- 0.091 | no | 5 | [0.628, 0.511, 0.759, 0.419, 0.608] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.900 +/- 0.040 | 0.708 +/- 0.107 | yes | 5 | [0.917, 0.950, 0.927, 0.853, 0.853] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.422 +/- 0.056 | 0.492 +/- 0.177 | no | 5 | [0.506, 0.379, 0.433, 0.448, 0.345] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.702 +/- 0.080 | 0.613 +/- 0.101 | yes | 5 | [0.618, 0.806, 0.694, 0.613, 0.778] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.042 +/- 0.006 | 0.102 +/- 0.087 | no | 4 | [0.038, 0.040, 0.053, 0.036] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.599 +/- 0.171 | 0.723 +/- 0.141 | no | 5 | [0.600, 0.451, 0.893, 0.408, 0.643] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.990 +/- 0.020 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.950, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.711 +/- 0.149 | 0.749 +/- 0.180 | no | 5 | [0.775, 0.729, 0.875, 0.747, 0.430] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.448 +/- 0.088 | 0.479 +/- 0.099 | no | 5 | [0.525, 0.567, 0.444, 0.338, 0.367] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.299 +/- 0.207 | 0.299 +/- 0.118 | yes | 5 | [0.162, 0.292, 0.200, 0.143, 0.700] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.626** (control: 0.635, prevalence: 0.372, beats control on 4/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

All source/shard hashes match the recorded A2 provenance. The model hash remains `c5c777f9dab45fb7ddb0d51efb5d71195d6e460e7c5c7e7ec2806c59e10e3700`. Leakage check passed with zero overlap across all three eval cohorts. Task populations, control scores, control folds, and k match A1 exactly.

`research/scoreboard.md` is unchanged: SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`. Training log: `logs/a2_normfill.log`. Checkpoints, commands, environment, provenance and summary: `models/checkpoints/a2_normfill/`. Metrics are rounded to three decimals by the harness; R_grad is rounded to four decimals. No code changes after the approved A2 commit.
