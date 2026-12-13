# Six-shard expanded corpus: sixshard_s42

- Date: 2026-10-16 19:34:03 PDT
- Code: `exp/synth-augment` at `ba52927` (A3 model code `84a4bfb`, `--seed`, provenance leakage guard). No code changes. Shards built by `c4d89b1` on `exp/new-datasets` (parsers for BrisT1D-Open and HUPA-UCM).
- Corpus: the four A3 shards plus `brist1d_open.npz` (3,656 subject-days, 20 T1D subjects, SHA-256 `7001a6f0...f227`) and `hupa_ucm.npz` (1,885 subject-days, 23 T1D subjects, SHA-256 `6d235fd2...2f6d`): **8,598 subject-days / 309 subjects** vs 3,057 / 266 for A3. No synthetic shard.
- **Corpus mix:** both new cohorts are T1D-only, so the corpus becomes heavily T1D (azt1d, manchester, brist1d_open, hupa_ucm vs big_ideas_lab and colas_2019 on the non-T1D side). No new T2D data.
- Device **MPS**, FP32, same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1). 150 epochs from scratch, VICReg **(0,0)**, batch **128**, lr **1e-4**, weight decay **1e-2**, EMA **0.997**, num-workers **0**, log-every **50**, **seed 42**.
- Leakage guard: 0 overlap between 3 eval cohorts and 309 subjects in 6 pretrain shards; checked before training and again at eval.

| Mean PR AUC | Delta vs A3 confirmed 0.679 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|
| 0.669 | -0.010 | 9/12 | 0.635 | 0.0000 | 0.0000 | 57 |

A3 confirmed = mean of `a3_masktoken` (0.677) and `a3_masktoken_rep1` (0.681).

**Training-loss note.** Same pattern as `synth_v2_s42`: epoch-average loss bottoms at epoch 57 (0.0390) and then rises steadily to 0.0742 at epoch 149 (epoch 70: 0.0396, 100: 0.0458, 120: 0.0558, 140: 0.0682). `best.pt` is the epoch-57 checkpoint, while the A3 checkpoints are from epochs 147-148. With about 2.8x the A3 corpus, each epoch has about 2.8x as many gradient steps, so epoch 57 here is roughly 160 A3-epochs of updates. `last.pt` (epoch 149) was not evaluated. Both expanded-corpus runs (synthetic and six-shard) show the rise; the real-only A3-size runs did not.

**Comparison caveats.** Single seeded run vs two unseeded A3 runs; this run's spread is not measured. Best-checkpoint epoch differs from A3 (see above).

## Exact commands and flags

Working directory: `.`.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz data/processed/brist1d_open.npz data/processed/hupa_ucm.npz \
  --run-name sixshard_s42 \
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
  --checkpoint models/checkpoints/sixshard_s42/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz data/processed/brist1d_open.npz data/processed/hupa_ucm.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/checkpoints/sixshard_s42/raw_eval_report.md
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## First, best and final epoch diagnostics

```text
Epoch 000 (41s) | loss 1.0742 (mcr 0.4089 td 0.6652 var 0.9103 [w=0.0000] cov 0.0152 [w=0.0000] | R_grad 0.0000)
Epoch 057 (11s) | loss 0.0390 (mcr 0.0211 td 0.0179 var 0.8543 [w=0.0000] cov 0.0309 [w=0.0000] | R_grad 0.0000)
Epoch 149 (10s) | loss 0.0742 (mcr 0.0408 td 0.0334 var 0.7668 [w=0.0000] cov 0.0695 [w=0.0000] | R_grad 0.0000)
```

## Per-task comparison vs A3 (and synthetic run for reference)

| Cohort | Task | Control | A3 | A3 rep1 | A3 mean | synth_v2 s42 | sixshard s42 | sixshard − A3 mean | sixshard beats control? |
|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.776 | 0.818 | 0.797 | 0.807 | 0.844 | +0.047 | no |
| cgmacros | insulin_resistance | 0.934 | 0.949 | 0.964 | 0.956 | 0.948 | 0.952 | -0.004 | yes |
| cgmacros | hyperlipidemia | 0.623 | 0.756 | 0.737 | 0.746 | 0.622 | 0.630 | -0.116 | yes |
| cgmacros | obesity | 0.708 | 0.900 | 0.868 | 0.884 | 0.852 | 0.870 | -0.014 | yes |
| shanghai | hypoglycemia | 0.492 | 0.589 | 0.505 | 0.547 | 0.540 | 0.510 | -0.037 | yes |
| shanghai | hyperlipidemia | 0.613 | 0.649 | 0.673 | 0.661 | 0.640 | 0.684 | +0.023 | yes |
| shanghai | obesity | 0.102 | 0.092 | 0.145 | 0.118 | 0.200 | 0.163 | +0.045 | yes |
| hall | diabetes | 0.723 | 0.687 | 0.748 | 0.718 | 0.729 | 0.757 | +0.039 | yes |
| hall | glucotype_severe | 0.990 | 1.000 | 0.990 | 0.995 | 0.990 | 0.990 | -0.005 | no |
| hall | insulin_resistance | 0.749 | 0.765 | 0.776 | 0.770 | 0.755 | 0.793 | +0.023 | yes |
| hall | hyperlipidemia | 0.479 | 0.548 | 0.530 | 0.539 | 0.519 | 0.395 | -0.144 | no |
| hall | obesity | 0.299 | 0.410 | 0.417 | 0.413 | 0.427 | 0.439 | +0.026 | yes |

## Per-task evaluation (raw harness output)

### CGM-FM eval results -- checkpoint `models/checkpoints/sixshard_s42/best.pt` (epoch 57)

- **Checkpoint:** `models/checkpoints/sixshard_s42/best.pt` (epoch 57)
- **Seed:** `0`
- **Pretrain shards (6):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/brist1d_open.npz`, `data/processed/colas_2019.npz`, `data/processed/hupa_ucm.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.844 +/- 0.089 | 0.906 +/- 0.087 | no | 5 | [0.833, 0.833, 0.833, 0.722, 1.000] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.952 +/- 0.048 | 0.934 +/- 0.051 | yes | 5 | [0.976, 0.856, 0.976, 0.968, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.630 +/- 0.028 | 0.623 +/- 0.091 | yes | 5 | [0.628, 0.659, 0.659, 0.622, 0.585] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.870 +/- 0.088 | 0.708 +/- 0.107 | yes | 5 | [0.812, 0.893, 1.000, 0.903, 0.739] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.510 +/- 0.146 | 0.492 +/- 0.177 | yes | 5 | [0.387, 0.567, 0.462, 0.767, 0.369] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.684 +/- 0.065 | 0.613 +/- 0.101 | yes | 5 | [0.576, 0.696, 0.756, 0.652, 0.742] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.163 +/- 0.106 | 0.102 +/- 0.087 | yes | 4 | [0.167, 0.053, 0.100, 0.333] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.757 +/- 0.135 | 0.723 +/- 0.141 | yes | 5 | [0.591, 0.747, 1.000, 0.692, 0.756] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.990 +/- 0.020 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.950, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.793 +/- 0.178 | 0.749 +/- 0.180 | yes | 5 | [0.887, 1.000, 0.893, 0.685, 0.501] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.395 +/- 0.037 | 0.479 +/- 0.099 | no | 5 | [0.338, 0.410, 0.430, 0.433, 0.365] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.439 +/- 0.217 | 0.299 +/- 0.118 | yes | 5 | [0.267, 0.643, 0.200, 0.333, 0.750] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.669** (control: 0.635, prevalence: 0.372, beats control on 9/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

- Leakage guard passed on all six shards; no synthetic shard, no override flag.
- Task populations, k, control PR-AUC and control fold scores identical to A3.
- Saved checkpoint args differ from `synth_v2_s42` only in `run_name` and `shards`.
- `research/scoreboard.md` not edited by this run: SHA-256 `2ef394ed7cca90233b651e669e1e53d59ae7fdade10b7d0589e958cc9b55aa9f` (the committed `ba52927` version).
- Logs: `logs/sixshard_s42.log` (train), `logs/sixshard_s42_eval.log` (eval). Checkpoints and raw eval report: `models/checkpoints/sixshard_s42/`.
- Metrics rounded to three decimals by the harness (A3-mean column computed with printf rounding, as in earlier reports); R_grad rounded to four. Completed the requested run and stopped.
