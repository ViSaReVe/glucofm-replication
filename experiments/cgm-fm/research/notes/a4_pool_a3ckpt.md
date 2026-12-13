# A4 mask-aware pooling, eval-only on A3 checkpoint: a4_pool_a3ckpt

- Date: 2026-10-16 16:53:38 PDT
- Commit: `dadd0969f630fa2273d068e897940804a5dc07a2` on `exp/a4-maskpool` (pushed to `origin/exp/a4-maskpool`; `main` untouched).
- Code change vs A3 (`84a4bfb`): `GlucoFMStyleJEPA.encode()` now mean-pools target-encoder tokens over observed patches only (hours with any observation, same definition as `embed_tokens` uses for the mask token, applied to both streams) instead of a plain mean over all 48 tokens. Plus a one-line comment fix in `forward()`. `forward()` pooling, used only for VICReg, is unchanged.
- **No retraining.** `encode()` is called only by `scripts/eval_harness.py`, and VICReg weights are (0,0), so training under A4 would be identical to A3. This report re-evaluates the existing checkpoint `models/checkpoints/a3_masktoken/best.pt` (epoch 148, 0-based) with the new pooling.
- Device **MPS**, same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1). Eval seed **0**, three cohorts / 12 tasks, same protocol.

| Checkpoint | Old pooling (all 48 tokens) | New pooling (observed only) | Delta | Wins vs control old | Wins vs control new | Control mean |
|---|---|---|---|---|---|---|
| `a3_masktoken` | 0.677 | 0.631 | -0.046 | 9/12 | 5/12 | 0.635 |

Old-pooling numbers are from `research/notes/a3_masktoken.md` (same checkpoint, commit `84a4bfb`).

## Exact command

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/a3_masktoken/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/eval/a4_pool_a3ckpt/raw_eval_report.md
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## Per-task: old vs new pooling

| Cohort | Task | Control | Old pooling | New pooling | Delta | New beats control? |
|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.776 | 0.858 | +0.082 | no |
| cgmacros | insulin_resistance | 0.934 | 0.949 | 0.952 | +0.003 | yes |
| cgmacros | hyperlipidemia | 0.623 | 0.756 | 0.598 | -0.158 | no |
| cgmacros | obesity | 0.708 | 0.900 | 0.829 | -0.071 | yes |
| shanghai | hypoglycemia | 0.492 | 0.589 | 0.436 | -0.153 | no |
| shanghai | hyperlipidemia | 0.613 | 0.649 | 0.658 | +0.009 | yes |
| shanghai | obesity | 0.102 | 0.092 | 0.049 | -0.043 | no |
| hall | diabetes | 0.723 | 0.687 | 0.520 | -0.167 | no |
| hall | glucotype_severe | 0.990 | 1.000 | 0.983 | -0.017 | no |
| hall | insulin_resistance | 0.749 | 0.765 | 0.736 | -0.029 | no |
| hall | hyperlipidemia | 0.479 | 0.548 | 0.568 | +0.020 | yes |
| hall | obesity | 0.299 | 0.410 | 0.388 | -0.022 | yes |

## Per-task evaluation (new pooling, raw harness output)

### CGM-FM eval results -- checkpoint `models/checkpoints/a3_masktoken/best.pt` (epoch 148)

- **Checkpoint:** `models/checkpoints/a3_masktoken/best.pt` (epoch 148)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.858 +/- 0.141 | 0.906 +/- 0.087 | no | 5 | [1.000, 0.917, 0.589, 0.867, 0.917] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.952 +/- 0.044 | 0.934 +/- 0.051 | yes | 5 | [0.944, 0.873, 1.000, 0.982, 0.962] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.598 +/- 0.124 | 0.623 +/- 0.091 | no | 5 | [0.594, 0.594, 0.789, 0.611, 0.399] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.829 +/- 0.127 | 0.708 +/- 0.107 | yes | 5 | [0.692, 1.000, 0.911, 0.871, 0.673] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.436 +/- 0.135 | 0.492 +/- 0.177 | no | 5 | [0.278, 0.525, 0.294, 0.451, 0.631] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.658 +/- 0.130 | 0.613 +/- 0.101 | yes | 5 | [0.459, 0.752, 0.784, 0.546, 0.746] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.049 +/- 0.016 | 0.102 +/- 0.087 | no | 4 | [0.042, 0.038, 0.077, 0.037] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.520 +/- 0.145 | 0.723 +/- 0.141 | no | 5 | [0.492, 0.500, 0.799, 0.408, 0.403] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.983 +/- 0.021 | 0.990 +/- 0.020 | no | 5 | [1.000, 0.967, 1.000, 0.950, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.736 +/- 0.175 | 0.749 +/- 0.180 | no | 5 | [0.817, 0.622, 0.875, 0.917, 0.451] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.568 +/- 0.083 | 0.479 +/- 0.099 | yes | 5 | [0.704, 0.543, 0.526, 0.458, 0.608] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.388 +/- 0.176 | 0.299 +/- 0.118 | yes | 5 | [0.208, 0.450, 0.250, 0.333, 0.700] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.631** (control: 0.635, prevalence: 0.372, beats control on 5/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

- Leakage check passed: 0 overlap between 3 eval cohorts and 266 subjects in 4 pretrain shards.
- Task populations, k, control PR-AUC and control fold scores identical to the old-pooling eval of the same checkpoint.
- `src/cgmfm/model.py` SHA-256 `765b0621ba5a9bf3414d379e095eeb052420e7de16bf45109e3b7b5d65d42df0`.
- `research/scoreboard.md` unchanged: SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`.
- Eval log: `logs/a4_pool_a3ckpt_eval.log`. Raw report: `models/eval/a4_pool_a3ckpt/raw_eval_report.md`. Checkpoint not modified.
- Metrics rounded to three decimals by the harness. Completed the requested eval and stopped.
