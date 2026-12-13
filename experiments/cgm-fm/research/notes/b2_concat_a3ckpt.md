# B2 per-stream concat pooling, eval-only on A3 checkpoint: b2_concat_a3ckpt

- Date: 2026-10-16 17:02:29 PDT
- Commit: `a1cc30a3084043bc32f44e77e4984cdb92111cc2` on `exp/b2-concat` (pushed to `origin/exp/b2-concat`; `main` untouched). Branch from `exp/a3-masktoken` (`84a4bfb`); independent of A4.
- Code change vs A3: `GlucoFMStyleJEPA.encode()` mean-pools state tokens (`ctx[:, :NUM_PATCHES]`) and event tokens (`ctx[:, NUM_PATCHES:]`) separately and concatenates them, giving a **256-D** embedding instead of the 128-D mean over all 48 tokens. Plus a one-line comment fix in `forward()`. `forward()` pooling, used only for VICReg, is unchanged.
- **No retraining.** `encode()` is called only by `scripts/eval_harness.py`, and VICReg weights are (0,0), so training under B2 would be identical to A3. This report re-evaluates the existing checkpoint `models/checkpoints/a3_masktoken/best.pt` (epoch 148, 0-based).
- Probe handles 256-D without changes: subject sums use `np.zeros_like(emb[j])` (`scripts/eval_harness.py:145`) and the probe matrix is `X = np.stack(df["model_embedding"].values)` (`scripts/eval_harness.py:344`). Embedding shape checked: (B, 256).
- Device **MPS**, same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1). Eval seed **0**, three cohorts / 12 tasks, same protocol.

| Checkpoint | 128-D (mean over 48 tokens) | 256-D (state ‖ event means) | Delta | Wins vs control 128-D | Wins vs control 256-D | Control mean |
|---|---|---|---|---|---|---|
| `a3_masktoken` | 0.677 | 0.650 | -0.027 | 9/12 | 6/12 | 0.635 |

128-D numbers are from `research/notes/a3_masktoken.md` (same checkpoint, commit `84a4bfb`).

**Interpretation caution.** The probe input doubles from 128 to 256 features while cohorts have 42-112 subjects and the probe (balanced logistic regression, default C=1, within-fold standardization) is unchanged. A drop can reflect probe overfitting or regularization interaction, not necessarily worse pooling. The 256-D vector also contains the 128-D mean as a linear combination (mean of the two halves), so information is not lost; any change comes from how the probe uses it. No conclusion drawn here beyond the numbers.

## Exact command

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/a3_masktoken/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/eval/b2_concat_a3ckpt/raw_eval_report.md
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## Per-task: 128-D vs 256-D

| Cohort | Task | Control | 128-D | 256-D | Delta | 256-D beats control? |
|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.776 | 0.818 | +0.042 | no |
| cgmacros | insulin_resistance | 0.934 | 0.949 | 0.961 | +0.012 | yes |
| cgmacros | hyperlipidemia | 0.623 | 0.756 | 0.687 | -0.069 | yes |
| cgmacros | obesity | 0.708 | 0.900 | 0.879 | -0.021 | yes |
| shanghai | hypoglycemia | 0.492 | 0.589 | 0.552 | -0.037 | yes |
| shanghai | hyperlipidemia | 0.613 | 0.649 | 0.679 | +0.030 | yes |
| shanghai | obesity | 0.102 | 0.092 | 0.122 | +0.030 | yes |
| hall | diabetes | 0.723 | 0.687 | 0.682 | -0.005 | no |
| hall | glucotype_severe | 0.990 | 1.000 | 0.990 | -0.010 | no |
| hall | insulin_resistance | 0.749 | 0.765 | 0.668 | -0.097 | no |
| hall | hyperlipidemia | 0.479 | 0.548 | 0.465 | -0.083 | no |
| hall | obesity | 0.299 | 0.410 | 0.295 | -0.115 | no |

## Per-task evaluation (256-D, raw harness output)

### CGM-FM eval results -- checkpoint `models/checkpoints/a3_masktoken/best.pt` (epoch 148)

- **Checkpoint:** `models/checkpoints/a3_masktoken/best.pt` (epoch 148)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.818 +/- 0.194 | 0.906 +/- 0.087 | no | 5 | [1.000, 0.917, 0.533, 1.000, 0.639] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.961 +/- 0.026 | 0.934 +/- 0.051 | yes | 5 | [0.948, 0.915, 0.976, 0.982, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.687 +/- 0.137 | 0.623 +/- 0.091 | yes | 5 | [0.728, 0.698, 0.659, 0.461, 0.887] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.879 +/- 0.069 | 0.708 +/- 0.107 | yes | 5 | [0.830, 0.893, 1.000, 0.877, 0.796] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.552 +/- 0.132 | 0.492 +/- 0.177 | yes | 5 | [0.571, 0.641, 0.444, 0.733, 0.368] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.679 +/- 0.097 | 0.613 +/- 0.101 | yes | 5 | [0.551, 0.795, 0.788, 0.608, 0.653] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.122 +/- 0.035 | 0.102 +/- 0.087 | yes | 4 | [0.167, 0.100, 0.143, 0.077] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.682 +/- 0.177 | 0.723 +/- 0.141 | no | 5 | [0.575, 0.646, 1.000, 0.710, 0.478] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.990 +/- 0.020 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.950, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.668 +/- 0.151 | 0.749 +/- 0.180 | no | 5 | [0.567, 0.887, 0.793, 0.618, 0.476] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.465 +/- 0.063 | 0.479 +/- 0.099 | no | 5 | [0.543, 0.387, 0.501, 0.392, 0.501] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.295 +/- 0.162 | 0.299 +/- 0.118 | no | 5 | [0.267, 0.583, 0.125, 0.167, 0.333] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.650** (control: 0.635, prevalence: 0.372, beats control on 6/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

- Leakage check passed: 0 overlap between 3 eval cohorts and 266 subjects in 4 pretrain shards.
- Task populations, k, control PR-AUC and control fold scores identical to the 128-D eval of the same checkpoint: yes.
- `src/cgmfm/model.py` SHA-256 `5d75d69e2969e2ef0819fff6d2884c10fadc4e138e45ea96132852458188e2c3`.
- `research/scoreboard.md` unchanged: SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`.
- Eval log: `logs/b2_concat_a3ckpt_eval.log`. Raw report: `models/eval/b2_concat_a3ckpt/raw_eval_report.md`. Checkpoint not modified.
- Metrics rounded to three decimals by the harness. Completed the requested eval and stopped.
