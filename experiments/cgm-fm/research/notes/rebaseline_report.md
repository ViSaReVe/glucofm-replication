# MPS re-baseline report

- Run: `baseline_rebaseline_20261016_mps`
- Date: 2026-10-16 14:08:15 PDT
- Base commit: `71c5794fa2cdbf4fdd3cebd18e9bb60dd8373ac8`; its parent is `b9862197158d93ff2be0cfb8faf466889ba9ff1a`.
- Gate: HEAD and `origin/eval-integrity` both `71c5794fa2cdbf4fdd3cebd18e9bb60dd8373ac8`.
- Device: **MPS**, FP32, no CPU fallback; Python 3.11.15, PyTorch 2.5.1.
- Local uncommitted compatibility changes: explicit `--device` in pretraining/evaluation and contiguous temporal-dynamics target slices for PyTorch 2.5.1 MPS Smooth L1. Architecture, objectives, weights and probe behavior are unchanged. Patch and source snapshots are saved with the checkpoints.
- Initial attempt failed on its first batch before any epoch completed. After the contiguous-slice fix, a real-data forward/backward/optimizer/EMA check passed, then training restarted from scratch.
- Completed all **150 epochs**, 23 batches/epoch, batch size 128, `drop_last=True`. No synthetic data or initialization checkpoint; pretraining seed is unseeded (the script has no seed option).

| Run | Base commit | Device | Date | Epochs | Best epoch (0-based) | Mean PR AUC | Delta vs 0.646 | Control mean | Beats control |
|---|---|---|---|---|---|---|---|---|---|
| baseline_rebaseline_20261016_mps | 71c5794fa2cdbf4fdd3cebd18e9bb60dd8373ac8 + local MPS patch | MPS | 2026-10-16 | 150 | 148 | 0.596 | -0.050 | 0.635 | 4/12 |

Best checkpoint: `models/checkpoints/baseline_rebaseline_20261016_mps/best.pt`, selected by lowest epoch-average **training loss**, epoch **148** (epoch **149 of 150**).

**Stopped after the requested 150 epochs; no extension run.**

```text
Epoch 148 (4s) | loss 3.6294 (mcr 0.4804 td 0.8905 var 0.0177 [w=0.4431] cov 1.8154 [w=1.8154] | R_grad 44.7319)
```

## Gate log

```text
71c5794 (HEAD -> eval-integrity, origin/eval-integrity) Harness provenance: --append/--seed, prevalence baseline, per-term loss and R_grad logging
b986219 Parser robustness: fail-loud corpus builders, NaN-preserving labels, per-subject Shanghai gridding
```

## Exact commands and flags

Working directory: `.`. Commands ran outside the sandbox to access MPS.

Pretraining:

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name baseline_rebaseline_20261016_mps \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --ema-momentum 0.997 \
  --vicreg-var-weight 25 \
  --vicreg-cov-weight 1 \
  --num-workers 0 \
  --log-every 50 \
  --device mps
```

Effective saved pretraining arguments (including unused defaults):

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
  "run_name": "baseline_rebaseline_20261016_mps",
  "epochs": 150,
  "batch_size": 128,
  "lr": 0.0001,
  "weight_decay": 0.01,
  "ema_momentum": 0.997,
  "num_workers": 0,
  "log_every": 50,
  "device": "mps",
  "vicreg_var_weight": 25.0,
  "vicreg_cov_weight": 1.0,
  "init_checkpoint": null
}
```

Evaluation:

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/baseline_rebaseline_20261016_mps/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out research/notes/rebaseline_report.md
```

Eval defaults left unchanged: `append=False`, `allow_derived_synthetic=False`. `probe_task` uses `n_splits=5`, `seed=0`, reduces k for small classes, scales within each training fold, and fits balanced logistic regression with `max_iter=2000`.

## Corpus and integrity

| Shard | Subject-days | Subjects | SHA-256 |
|---|---|---|---|
| `data/processed/big_ideas_lab.npz` | 150 | 16 | `aee4143166038cfde21971766a07a5d3291f4d13a1ed06df837a165f56de566b` |
| `data/processed/colas_2019.npz` | 208 | 208 | `733fb87e434d4f3ef8873af872e4b980e5a2a578b94a49035788111f7493a610` |
| `data/processed/azt1d.npz` | 1063 | 25 | `8b0b57102865e2e1a57d1180cbf642b30fc33e2ae7b8a604abddb4fdd2637d2d` |
| `data/processed/manchester.npz` | 1636 | 17 | `58c0a8938397b94f8df201d4ec4309427f3650f793a8065b20489d942fa66677` |

Total: **3,057 subject-days / 266 subjects**. Exact four v9 dataset shards, no synthetic. Current local shards contain one more subject-day than the historical 3,056-day description. Leakage guard passed with zero eval/pretrain subject overlap; checkpoint shard lineage matches the four supplied shards.

## Comparison with historical v9

New mean **0.596**, delta **-0.050** versus historical **0.646**. Beats the freshly evaluated control on **4/12** tasks (historical v9: 6/12). Metrics are rounded to three decimals by the harness.

- Newly beats control: none.
- Previously beat control, now does not: `cgmacros/hyperlipidemia`, `cgmacros/obesity`.

This delta is a historical comparison, not an isolated training-only effect: the corrected harness drops unknown labels that the old table counted as negatives. Shanghai hyperlipidemia drops 17 (N=95 rather than 112), Hall insulin resistance drops 15 (N=42 rather than 57), and Hall hyperlipidemia drops 1 (N=56 rather than 57). Their newly evaluated controls therefore differ too. Flip descriptions compare old and new win status against each run's own control. No statistical significance is inferred.

## Complete harness output

### CGM-FM eval results -- checkpoint `models/checkpoints/baseline_rebaseline_20261016_mps/best.pt` (epoch 148)

- **Checkpoint:** `models/checkpoints/baseline_rebaseline_20261016_mps/best.pt` (epoch 148)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.558 +/- 0.102 | 0.906 +/- 0.087 | no | 5 | [0.700, 0.639, 0.476, 0.421, 0.556] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.947 +/- 0.072 | 0.934 +/- 0.051 | yes | 5 | [0.915, 0.818, 1.000, 1.000, 1.000] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.612 +/- 0.221 | 0.623 +/- 0.091 | no | 5 | [0.876, 0.877, 0.526, 0.402, 0.381] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.700 +/- 0.139 | 0.708 +/- 0.107 | no | 5 | [0.750, 0.917, 0.723, 0.512, 0.596] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.410 +/- 0.134 | 0.492 +/- 0.177 | no | 5 | [0.604, 0.417, 0.193, 0.371, 0.467] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.698 +/- 0.083 | 0.613 +/- 0.101 | yes | 5 | [0.578, 0.818, 0.757, 0.660, 0.675] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.098 +/- 0.088 | 0.102 +/- 0.087 | no | 4 | [0.059, 0.043, 0.250, 0.040] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.576 +/- 0.123 | 0.723 +/- 0.141 | no | 5 | [0.525, 0.469, 0.817, 0.531, 0.540] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.978 +/- 0.045 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.887, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.616 +/- 0.157 | 0.749 +/- 0.180 | no | 5 | [0.444, 0.804, 0.732, 0.685, 0.415] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.492 +/- 0.128 | 0.479 +/- 0.099 | yes | 5 | [0.694, 0.351, 0.358, 0.533, 0.524] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.463 +/- 0.165 | 0.299 +/- 0.118 | yes | 5 | [0.367, 0.583, 0.200, 0.500, 0.667] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.596** (control: 0.635, prevalence: 0.372, beats control on 4/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Artifacts

- Training log: `logs/baseline_rebaseline_20261016_mps.log`.
- Checkpoints and provenance: `models/checkpoints/baseline_rebaseline_20261016_mps/` (`best.pt`, `last.pt`, `provenance.json`, `commands.json`, `environment.txt`, `device_support.patch`, source snapshots).
- `research/scoreboard.md` was not edited; SHA-256 remains `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`.
- No commits or pushes.
