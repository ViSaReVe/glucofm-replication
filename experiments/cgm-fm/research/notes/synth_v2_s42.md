# Synthetic augmentation (clean v2): synth_v2_s42

- Date: 2026-10-16 18:15:57 PDT
- Commits on `exp/synth-augment` (pushed to `origin/exp/synth-augment`; `main` untouched): `efde5df` "Clean synthetic_v2 from pretrain cohorts only, with provenance", `e35bb71` "Guard: provenance-based synthetic check replaces name refusal". Branch from `exp/seed-support` (`7869daf`): A3 model code (`84a4bfb`) plus `--seed`, no B3 masking, A3 pooling in `encode()`.
- Model/training code identical to A3 apart from `--seed`. Only the pretraining corpus changes: four real shards plus `data/processed/synthetic_v2.npz`.
- **synthetic_v2** (SHA-256 `445274ca013d7e897962ba7b65197d11a61dd69a3b9817b6ac6281c3d0e629b4`): 300 synthetic subjects x 10 days = 3,000 subject-days, generated only from pretrain cohorts. Diabetic pool azt1d + manchester (T1D, 42 subjects, 2,699 days); healthy pool big_ideas_lab + colas_2019 with HbA1c<5.7 (77 subjects, 143 days). No CGMacros/Shanghai/Hall traces or labels, no CGMacros variability multipliers. Provenance embedded in the shard. `synthetic_v1` not used and unchanged.
- **Limitation: no T2D patterns in this synthetic data.** Its diabetic class is T1D-on-AID only. The healthy template rests on 143 real days.
- Device **MPS**, FP32, same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1). 150 epochs from scratch, **6,057 subject-days** (3,057 real + 3,000 synthetic), VICReg **(0,0)**, batch **128**, lr **1e-4**, weight decay **1e-2**, EMA **0.997**, num-workers **0**, log-every **50**, **seed 42**.
- Leakage guard (upgraded): `synthetic_v2.npz: provenance OK`; 0 overlap between 3 eval cohorts and 566 subjects in 5 pretrain shards. No `--allow-derived-synthetic`.

| Mean PR AUC | Delta vs A3 confirmed 0.679 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|
| 0.669 | -0.010 | 9/12 | 0.635 | 0.0000 | 0.0000 | 71 |

A3 confirmed = mean of `a3_masktoken` (0.677) and `a3_masktoken_rep1` (0.681).

**Training-loss note.** Epoch-average loss bottoms at epoch 71 (0.0393) and then rises steadily to 0.0601 at epoch 149 (epoch 80: 0.0397, 100: 0.0424, 120: 0.0477, 140: 0.0549). Earlier real-only runs kept improving to epochs 145-148. `best.pt` is therefore the epoch-71 checkpoint, so this eval compares a mid-training checkpoint against end-of-training A3 checkpoints. The JEPA loss is measured against a moving EMA target, so a rising loss is not by itself evidence of worse representations, but the checkpoint-selection difference is a confound. `last.pt` (epoch 149) was not evaluated.

**Comparison caveats.** Single seeded run vs two unseeded A3 runs; augmented-run spread is not measured. The corpus roughly doubles, so the run sees about twice as many gradient steps per epoch.

## Exact commands and flags

Working directory: `.`.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz data/processed/synthetic_v2.npz \
  --run-name synth_v2_s42 \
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
  --checkpoint models/checkpoints/synth_v2_s42/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz data/processed/synthetic_v2.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/checkpoints/synth_v2_s42/raw_eval_report.md
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## First and final epoch diagnostics

```text
Epoch 000 (19s) | loss 1.1740 (mcr 0.4476 td 0.7264 var 0.8981 [w=0.0000] cov 0.0247 [w=0.0000] | R_grad 0.0000)
Epoch 071 (8s) | loss 0.0393 (mcr 0.0212 td 0.0181 var 0.8880 [w=0.0000] cov 0.0314 [w=0.0000] | R_grad 0.0000)
Epoch 149 (8s) | loss 0.0601 (mcr 0.0350 td 0.0251 var 0.8287 [w=0.0000] cov 0.0433 [w=0.0000] | R_grad 0.0000)
```

## Per-task comparison vs A3

| Cohort | Task | Control | A3 | A3 rep1 | A3 mean | synth_v2 s42 | synth − A3 mean | synth beats control? |
|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.776 | 0.818 | 0.797 | 0.807 | +0.010 | no |
| cgmacros | insulin_resistance | 0.934 | 0.949 | 0.964 | 0.956 | 0.948 | -0.008 | yes |
| cgmacros | hyperlipidemia | 0.623 | 0.756 | 0.737 | 0.746 | 0.622 | -0.124 | no |
| cgmacros | obesity | 0.708 | 0.900 | 0.868 | 0.884 | 0.852 | -0.032 | yes |
| shanghai | hypoglycemia | 0.492 | 0.589 | 0.505 | 0.547 | 0.540 | -0.007 | yes |
| shanghai | hyperlipidemia | 0.613 | 0.649 | 0.673 | 0.661 | 0.640 | -0.021 | yes |
| shanghai | obesity | 0.102 | 0.092 | 0.145 | 0.118 | 0.200 | +0.082 | yes |
| hall | diabetes | 0.723 | 0.687 | 0.748 | 0.718 | 0.729 | +0.011 | yes |
| hall | glucotype_severe | 0.990 | 1.000 | 0.990 | 0.995 | 0.990 | -0.005 | no |
| hall | insulin_resistance | 0.749 | 0.765 | 0.776 | 0.770 | 0.755 | -0.015 | yes |
| hall | hyperlipidemia | 0.479 | 0.548 | 0.530 | 0.539 | 0.519 | -0.020 | yes |
| hall | obesity | 0.299 | 0.410 | 0.417 | 0.413 | 0.427 | +0.014 | yes |

## Per-task evaluation (raw harness output)

### CGM-FM eval results -- checkpoint `models/checkpoints/synth_v2_s42/best.pt` (epoch 71)

- **Checkpoint:** `models/checkpoints/synth_v2_s42/best.pt` (epoch 71)
- **Seed:** `0`
- **Pretrain shards (5):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`, `data/processed/synthetic_v2.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.807 +/- 0.144 | 0.906 +/- 0.087 | no | 5 | [1.000, 0.589, 0.806, 0.722, 0.917] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.948 +/- 0.031 | 0.934 +/- 0.051 | yes | 5 | [0.948, 0.915, 0.911, 0.982, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.622 +/- 0.120 | 0.623 +/- 0.091 | no | 5 | [0.609, 0.512, 0.853, 0.568, 0.567] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.852 +/- 0.051 | 0.708 +/- 0.107 | yes | 5 | [0.854, 0.893, 0.903, 0.853, 0.759] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.540 +/- 0.067 | 0.492 +/- 0.177 | yes | 5 | [0.461, 0.587, 0.467, 0.632, 0.550] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.640 +/- 0.088 | 0.613 +/- 0.101 | yes | 5 | [0.476, 0.635, 0.662, 0.730, 0.697] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.200 +/- 0.097 | 0.102 +/- 0.087 | yes | 4 | [0.250, 0.333, 0.125, 0.091] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.729 +/- 0.151 | 0.723 +/- 0.141 | yes | 5 | [0.716, 0.585, 1.000, 0.590, 0.756] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.990 +/- 0.020 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.950, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.755 +/- 0.151 | 0.749 +/- 0.180 | yes | 5 | [0.747, 1.000, 0.768, 0.733, 0.525] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.519 +/- 0.089 | 0.479 +/- 0.099 | yes | 5 | [0.678, 0.424, 0.543, 0.500, 0.451] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.427 +/- 0.193 | 0.299 +/- 0.118 | yes | 5 | [0.267, 0.417, 0.200, 0.500, 0.750] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.669** (control: 0.635, prevalence: 0.372, beats control on 9/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

- Leakage guard passed with provenance check; no override flag.
- Task populations, k, control PR-AUC and control fold scores identical to A3.
- Saved checkpoint args list all five shards, `seed=42`, `synthetic=False` (the `--synthetic` smoke-test flag, unrelated to `synthetic_v2`).
- `research/scoreboard.md` unchanged: SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`.
- Logs: `logs/synth_v2_s42.log` (train), `logs/synth_v2_s42_eval.log` (eval). Checkpoints and raw eval report: `models/checkpoints/synth_v2_s42/`.
- Metrics rounded to three decimals by the harness; R_grad rounded to four. No code changes after `e35bb71`. Completed the requested run and stopped.
