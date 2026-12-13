# A3 mask token identity: a3_masktoken

- Date: 2026-10-16 16:25:15 PDT
- Commit: `84a4bfb765a5d61d999b766ad29d7bc763c8d5c6` (pushed to `origin/exp/a3-masktoken`; `main` untouched).
- Branch: `exp/a3-masktoken`, on top of A2 commit `d95d40a`.
- Code change (only): `src/cgmfm/model.py` `DualStreamEncoder.embed_tokens`. Fully missing patches now get `mask_token + hour_emb + stream_type_embed[stream]` instead of bare `mask_token`, so masked slots keep hour and stream identity. No changes to training or eval scripts.
- Device: **MPS**, FP32. Same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1) as A2.
- Full **150 epochs** from scratch; same four real shards (266 pretrain subjects), no synthetic data. VICReg **(0,0)**, batch **128**, lr **1e-4**, weight decay **1e-2**, EMA **0.997**, num-workers **0**, log-every **50**.
- Saved training arguments match A2 `a2_normfill` exactly except run name. Training unseeded (script default, same as A2); eval seed **0**, three cohorts / 12 tasks.

| Mean PR AUC | Delta vs A2 0.626 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|
| 0.677 | +0.051 | 9/12 | 0.635 | 0.0000 | 0.0000 | 148 |

Best checkpoint: `models/checkpoints/a3_masktoken/best.pt`, selected by lowest epoch-average training loss (0.0403) at epoch **148** (one-based 149/150). Last checkpoint is epoch 149. Single unseeded training run; no seed replicates, so run-to-run variance is not measured.

## Exact commands and flags

Working directory: `.`.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name a3_masktoken \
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
  --checkpoint models/checkpoints/a3_masktoken/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/checkpoints/a3_masktoken/raw_eval_report.md
```

Saved training arguments (from checkpoint):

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
  "run_name": "a3_masktoken",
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
Epoch 000 (5s) | loss 1.2561 (mcr 0.4948 td 0.7612 var 0.8878 [w=0.0000] cov 0.0298 [w=0.0000] | R_grad 0.0000)
Epoch 149 (4s) | loss 0.0405 (mcr 0.0216 td 0.0189 var 0.8412 [w=0.0000] cov 0.0523 [w=0.0000] | R_grad 0.0000)
```

A2 for reference: epoch 149 loss 0.0650 (mcr 0.0331, td 0.0320). A3 final training loss is lower (0.0405), consistent with masked slots now being distinguishable by position/stream.

## Per-task evaluation

### CGM-FM eval results -- checkpoint `models/checkpoints/a3_masktoken/best.pt` (epoch 148)

- **Checkpoint:** `models/checkpoints/a3_masktoken/best.pt` (epoch 148)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.776 +/- 0.150 | 0.906 +/- 0.087 | no | 5 | [0.833, 0.756, 0.533, 0.756, 1.000] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.949 +/- 0.042 | 0.934 +/- 0.051 | yes | 5 | [0.931, 0.873, 0.976, 0.982, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.756 +/- 0.099 | 0.623 +/- 0.091 | yes | 5 | [0.628, 0.821, 0.885, 0.653, 0.793] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.900 +/- 0.067 | 0.708 +/- 0.107 | yes | 5 | [0.830, 1.000, 0.943, 0.903, 0.826] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.589 +/- 0.062 | 0.492 +/- 0.177 | yes | 5 | [0.542, 0.644, 0.507, 0.577, 0.675] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.649 +/- 0.088 | 0.613 +/- 0.101 | yes | 5 | [0.502, 0.760, 0.641, 0.629, 0.715] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.092 +/- 0.020 | 0.102 +/- 0.087 | no | 4 | [0.111, 0.059, 0.100, 0.100] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.687 +/- 0.171 | 0.723 +/- 0.141 | no | 5 | [0.600, 0.567, 1.000, 0.733, 0.533] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 1.000 +/- 0.000 | 0.990 +/- 0.020 | yes | 5 | [1.000, 1.000, 1.000, 1.000, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.765 +/- 0.180 | 0.749 +/- 0.180 | yes | 5 | [0.771, 1.000, 0.893, 0.685, 0.476] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.548 +/- 0.155 | 0.479 +/- 0.099 | yes | 5 | [0.585, 0.387, 0.830, 0.466, 0.469] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.410 +/- 0.193 | 0.299 +/- 0.118 | yes | 5 | [0.267, 0.583, 0.250, 0.250, 0.700] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.677** (control: 0.635, prevalence: 0.372, beats control on 9/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Delta vs A2 per task

| Cohort | Task | A2 PR-AUC | A3 PR-AUC | Delta | A3 beats control? |
|---|---|---|---|---|---|
| cgmacros | diabetes | 0.829 | 0.776 | -0.053 | no |
| cgmacros | insulin_resistance | 0.985 | 0.949 | -0.036 | yes |
| cgmacros | hyperlipidemia | 0.585 | 0.756 | +0.171 | yes |
| cgmacros | obesity | 0.900 | 0.900 | +0.000 | yes |
| shanghai | hypoglycemia | 0.422 | 0.589 | +0.167 | yes |
| shanghai | hyperlipidemia | 0.702 | 0.649 | -0.053 | yes |
| shanghai | obesity | 0.042 | 0.092 | +0.050 | no |
| hall | diabetes | 0.599 | 0.687 | +0.088 | no |
| hall | glucotype_severe | 0.990 | 1.000 | +0.010 | yes |
| hall | insulin_resistance | 0.711 | 0.765 | +0.054 | yes |
| hall | hyperlipidemia | 0.448 | 0.548 | +0.100 | yes |
| hall | obesity | 0.299 | 0.410 | +0.111 | yes |

## Integrity and artifacts

- Leakage check passed: 0 overlap between 3 eval cohorts and 266 subjects in 4 pretrain shards.
- Task populations (N, N positive, N dropped, prevalence), k, control PR-AUC and control fold scores are identical to A2, so the comparison is apples-to-apples on the probe side.
- `src/cgmfm/model.py` SHA-256 now `cf8f64bc06590f6093d9e1b07e0bab7b183374978950c86f6a3dd8d0f4514b66` (A2: `c5c777f9...`); this is the only code change.
- `research/scoreboard.md` unchanged: SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`.
- Logs: `logs/a3_masktoken.log` (train), `logs/a3_masktoken_eval.log` (eval). Checkpoints, commands and raw eval report: `models/checkpoints/a3_masktoken/`.
- Metrics rounded to three decimals by the harness; R_grad rounded to four. No code changes after the A3 commit. Completed the requested run and stopped; no extension.
