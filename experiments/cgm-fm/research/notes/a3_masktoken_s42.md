# A3 seed-42 control: a3_masktoken_s42

- Date: 2026-10-16 19:48 PDT
- Commit: `ba52927f92f4550863e32bb84dbb7b0484a546b8` on `exp/synth-augment` (local; nothing committed or pushed; `main` untouched). No tracked changes at run time.
- Code: **plain A3**. `src/cgmfm/model.py` byte-identical to the A3 commit `84a4bfb` (`git diff 84a4bfb ba52927 -- src/cgmfm/model.py` empty). Changes since A3 are only in scripts: `pretrain_baseline.py` (`--seed`), `eval_harness.py` (provenance-based synthetic guard), `generate_synthetic_cohort.py` (not used here).
- Purpose: seed control. A3 was only ever run unseeded; the three later experiments (B3, synth_v2, six-shard) all used `--seed 42`, so the seed was confounded with every change. This run is A3 with only `--seed 42` added.
- Device: **MPS**, FP32. Same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1).
- Full **150 epochs** from scratch; same four real shards (266 pretrain subjects), no synthetic data. VICReg **(0,0)**, batch **128**, lr **1e-4**, weight decay **1e-2**, EMA **0.997**, num-workers **0**, log-every **50**, **seed 42** (run header: `seed=42`).
- Saved training arguments match `a3_masktoken` exactly except `run_name` and `seed` (A3: absent/None, this run: 42). Eval seed **0**, three cohorts / 12 tasks.

| Mean PR AUC | Delta vs A3 confirmed 0.679 | Wins vs control | Control mean | R_grad epoch 0 | R_grad epoch 149 | Best epoch (0-based) |
|---|---|---|---|---|---|---|
| 0.659 | -0.020 | 7/12 | 0.635 | 0.0000 | 0.0000 | 149 |

A3 confirmed = mean of `a3_masktoken` (0.677) and `a3_masktoken_rep1` (0.681). Best checkpoint `models/checkpoints/a3_masktoken_s42/best.pt`, lowest epoch-average training loss (0.0366) at epoch **149** (final epoch; best = last). Training loss is directly comparable to A3 (same objective and masking).

**Answer: yes, both hyperlipidemia tasks drop under seed 42 for plain A3.** CGMacros hyperlipidemia 0.593 (A3 mean 0.746, -0.153; below control 0.623). Hall hyperlipidemia 0.462 (A3 mean 0.539, -0.077; below control 0.479). The CGMacros hyperlipidemia drop seen in B3 (0.571), synth_v2 (0.622) and six-shard (0.630) is reproduced by the seed alone, so it is not evidence against those changes. On Hall hyperlipidemia, plain A3 s42 also drops, but B3 (0.379) and six-shard (0.395) sit a further ~0.07-0.08 below it, while synth_v2 (0.519) sits above it; with fold std ~0.04-0.10 and one seed each, that residual gap is not resolved.

**Matched-seed view.** Against A3 s42 (0.659) instead of A3 confirmed (0.679): B3 s42 -0.008, synth_v2 s42 +0.010, six-shard s42 +0.010. A3's own run-to-run spread is now at least 0.022 (0.659 to 0.681 over three runs), larger than the 0.004 the two unseeded runs suggested and comparable to every delta measured so far.

**Comparison caveats.** Single run per seed. Seed 42 is one draw, not a "bad seed" diagnosis: the unseeded A3 runs are also single random draws, so this measures run-to-run variance, not a seed-42 effect. A shared seed only partly matches the other s42 runs: B3 changes mask sampling (different RNG consumption) and synth_v2 / six-shard change the data, so their training trajectories diverge from this one after the first step regardless.

## Exact commands and flags

Working directory: `.`.

Pretraining (stdout/stderr to `logs/a3_masktoken_s42.log`):

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name a3_masktoken_s42 \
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

Evaluation (stdout/stderr to `logs/a3_masktoken_s42_eval.log`):

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/a3_masktoken_s42/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/checkpoints/a3_masktoken_s42/raw_eval_report.md
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## First and final epoch diagnostics

```text
Epoch 000 (15s) | loss 1.2940 (mcr 0.4934 td 0.8006 var 0.8850 [w=0.0000] cov 0.0328 [w=0.0000] | R_grad 0.0000)
Epoch 149 (4s) | loss 0.0366 (mcr 0.0199 td 0.0166 var 0.8836 [w=0.0000] cov 0.0267 [w=0.0000] | R_grad 0.0000)
```

## Per-task comparison vs A3 and the seed-42 runs

| Cohort | Task | Control | A3 | A3 rep1 | A3 mean | A3 s42 | A3 s42 − A3 mean | A3 s42 beats control? | B3 s42 | synth_v2 s42 | sixshard s42 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.776 | 0.818 | 0.797 | 0.758 | -0.039 | no | 0.829 | 0.807 | 0.844 |
| cgmacros | insulin_resistance | 0.934 | 0.949 | 0.964 | 0.956 | 0.966 | +0.010 | yes | 0.937 | 0.948 | 0.952 |
| cgmacros | hyperlipidemia | 0.623 | 0.756 | 0.737 | 0.746 | 0.593 | -0.153 | no | 0.571 | 0.622 | 0.630 |
| cgmacros | obesity | 0.708 | 0.900 | 0.868 | 0.884 | 0.871 | -0.013 | yes | 0.838 | 0.852 | 0.870 |
| shanghai | hypoglycemia | 0.492 | 0.589 | 0.505 | 0.547 | 0.623 | +0.076 | yes | 0.567 | 0.540 | 0.510 |
| shanghai | hyperlipidemia | 0.613 | 0.649 | 0.673 | 0.661 | 0.688 | +0.027 | yes | 0.708 | 0.640 | 0.684 |
| shanghai | obesity | 0.102 | 0.092 | 0.145 | 0.118 | 0.154 | +0.036 | yes | 0.111 | 0.200 | 0.163 |
| hall | diabetes | 0.723 | 0.687 | 0.748 | 0.718 | 0.692 | -0.026 | no | 0.739 | 0.729 | 0.757 |
| hall | glucotype_severe | 0.990 | 1.000 | 0.990 | 0.995 | 0.990 | -0.005 | no | 0.978 | 0.990 | 0.990 |
| hall | insulin_resistance | 0.749 | 0.765 | 0.776 | 0.770 | 0.757 | -0.013 | yes | 0.718 | 0.755 | 0.793 |
| hall | hyperlipidemia | 0.479 | 0.548 | 0.530 | 0.539 | 0.462 | -0.077 | no | 0.379 | 0.519 | 0.395 |
| hall | obesity | 0.299 | 0.410 | 0.417 | 0.413 | 0.354 | -0.059 | yes | 0.440 | 0.427 | 0.439 |
| **mean** | | **0.635** | **0.677** | **0.681** | **0.679** | **0.659** | **-0.020** | **7/12** | **0.651** | **0.669** | **0.669** |

Control PR-AUC is identical across all six runs on every task (asserted when building this table).

## Per-task evaluation (raw harness output)

### CGM-FM eval results -- checkpoint `models/checkpoints/a3_masktoken_s42/best.pt` (epoch 149)

- **Checkpoint:** `models/checkpoints/a3_masktoken_s42/best.pt` (epoch 149)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.758 +/- 0.122 | 0.906 +/- 0.087 | no | 5 | [0.833, 0.833, 0.533, 0.722, 0.867] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.966 +/- 0.036 | 0.934 +/- 0.051 | yes | 5 | [0.976, 0.897, 0.976, 0.982, 1.000] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.593 +/- 0.067 | 0.623 +/- 0.091 | no | 5 | [0.594, 0.492, 0.696, 0.622, 0.560] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.871 +/- 0.092 | 0.708 +/- 0.107 | yes | 5 | [0.775, 0.893, 1.000, 0.927, 0.759] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.623 +/- 0.097 | 0.492 +/- 0.177 | yes | 5 | [0.525, 0.660, 0.494, 0.744, 0.690] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.688 +/- 0.075 | 0.613 +/- 0.101 | yes | 5 | [0.569, 0.632, 0.730, 0.758, 0.751] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.154 +/- 0.073 | 0.102 +/- 0.087 | yes | 4 | [0.250, 0.077, 0.091, 0.200] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.692 +/- 0.141 | 0.723 +/- 0.141 | no | 5 | [0.548, 0.585, 0.950, 0.678, 0.698] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.990 +/- 0.020 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.950, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.757 +/- 0.180 | 0.749 +/- 0.180 | yes | 5 | [0.733, 1.000, 0.893, 0.685, 0.476] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.462 +/- 0.048 | 0.479 +/- 0.099 | no | 5 | [0.419, 0.432, 0.493, 0.542, 0.427] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.354 +/- 0.206 | 0.299 +/- 0.118 | yes | 5 | [0.226, 0.292, 0.167, 0.333, 0.750] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.659** (control: 0.635, prevalence: 0.372, beats control on 7/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

- Leakage check passed: 0 overlap between 3 eval cohorts and 266 subjects in 4 pretrain shards.
- Task populations, k, control PR-AUC and control fold scores identical to A3.
- SHA-256: `src/cgmfm/model.py` `cf8f64bc06590f6093d9e1b07e0bab7b183374978950c86f6a3dd8d0f4514b66`; `scripts/pretrain_baseline.py` `74edfcd7ff11478e5b3d8dcd63c5e5cb5e0ac3ced592e1a09fbb2467639477d3`.
- `research/scoreboard.md` not edited: SHA-256 `2ef394ed7cca90233b651e669e1e53d59ae7fdade10b7d0589e958cc9b55aa9f` (as committed at `ba52927`).
- Logs: `logs/a3_masktoken_s42.log` (train), `logs/a3_masktoken_s42_eval.log` (eval). The train log repeats the run header and final summary lines because the script writes the same file that stdout was redirected to; all 150 epoch lines appear once. Checkpoints and raw eval report: `models/checkpoints/a3_masktoken_s42/`.
- Metrics rounded to three decimals by the harness; R_grad rounded to four. No code changes. Completed the requested run and stopped.
