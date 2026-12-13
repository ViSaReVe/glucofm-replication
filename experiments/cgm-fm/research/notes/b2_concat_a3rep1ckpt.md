# B2 per-stream concat pooling, eval-only on A3 checkpoint: b2_concat_a3rep1ckpt

- Date: 2026-10-16 17:02:29 PDT
- Commit: `a1cc30a3084043bc32f44e77e4984cdb92111cc2` on `exp/b2-concat` (pushed to `origin/exp/b2-concat`; `main` untouched). Branch from `exp/a3-masktoken` (`84a4bfb`); independent of A4.
- Code change vs A3: `GlucoFMStyleJEPA.encode()` mean-pools state tokens (`ctx[:, :NUM_PATCHES]`) and event tokens (`ctx[:, NUM_PATCHES:]`) separately and concatenates them, giving a **256-D** embedding instead of the 128-D mean over all 48 tokens. Plus a one-line comment fix in `forward()`. `forward()` pooling, used only for VICReg, is unchanged.
- **No retraining.** `encode()` is called only by `scripts/eval_harness.py`, and VICReg weights are (0,0), so training under B2 would be identical to A3. This report re-evaluates the existing checkpoint `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147, 0-based).
- Probe handles 256-D without changes: subject sums use `np.zeros_like(emb[j])` (`scripts/eval_harness.py:145`) and the probe matrix is `X = np.stack(df["model_embedding"].values)` (`scripts/eval_harness.py:344`). Embedding shape checked: (B, 256).
- Device **MPS**, same `.venv/bin/python` (Python 3.11.15 / PyTorch 2.5.1). Eval seed **0**, three cohorts / 12 tasks, same protocol.

| Checkpoint | 128-D (mean over 48 tokens) | 256-D (state ‖ event means) | Delta | Wins vs control 128-D | Wins vs control 256-D | Control mean |
|---|---|---|---|---|---|---|
| `a3_masktoken_rep1` | 0.681 | 0.670 | -0.011 | 10/12 | 8/12 | 0.635 |

128-D numbers are from `research/notes/a3_masktoken_rep1.md` (same checkpoint, commit `84a4bfb`).

**Interpretation caution.** The probe input doubles from 128 to 256 features while cohorts have 42-112 subjects and the probe (balanced logistic regression, default C=1, within-fold standardization) is unchanged. A drop can reflect probe overfitting or regularization interaction, not necessarily worse pooling. The 256-D vector also contains the 128-D mean as a linear combination (mean of the two halves), so information is not lost; any change comes from how the probe uses it. No conclusion drawn here beyond the numbers.

## Exact command

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/a3_masktoken_rep1/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/eval/b2_concat_a3rep1ckpt/raw_eval_report.md
```

Evaluation defaults: append=False, allow_derived_synthetic=False, probe k=5 (Shanghai obesity k=4), seed=0, within-fold standardization, balanced logistic regression with max_iter=2000.

## Per-task: 128-D vs 256-D

| Cohort | Task | Control | 128-D | 256-D | Delta | 256-D beats control? |
|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.818 | 0.913 | +0.095 | yes |
| cgmacros | insulin_resistance | 0.934 | 0.964 | 0.969 | +0.005 | yes |
| cgmacros | hyperlipidemia | 0.623 | 0.737 | 0.662 | -0.075 | yes |
| cgmacros | obesity | 0.708 | 0.868 | 0.845 | -0.023 | yes |
| shanghai | hypoglycemia | 0.492 | 0.505 | 0.519 | +0.014 | yes |
| shanghai | hyperlipidemia | 0.613 | 0.673 | 0.702 | +0.029 | yes |
| shanghai | obesity | 0.102 | 0.145 | 0.175 | +0.030 | yes |
| hall | diabetes | 0.723 | 0.748 | 0.706 | -0.042 | no |
| hall | glucotype_severe | 0.990 | 0.990 | 0.990 | +0.000 | no |
| hall | insulin_resistance | 0.749 | 0.776 | 0.718 | -0.058 | no |
| hall | hyperlipidemia | 0.479 | 0.530 | 0.470 | -0.060 | no |
| hall | obesity | 0.299 | 0.417 | 0.377 | -0.040 | yes |

## Per-task evaluation (256-D, raw harness output)

### CGM-FM eval results -- checkpoint `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)

- **Checkpoint:** `models/checkpoints/a3_masktoken_rep1/best.pt` (epoch 147)
- **Seed:** `0`
- **Pretrain shards (4):** `data/processed/azt1d.npz`, `data/processed/big_ideas_lab.npz`, `data/processed/colas_2019.npz`, `data/processed/manchester.npz`

Subject-disjoint k-fold linear probing, GlucoFM-style protocol. "Control" = 6-feature hand-crafted glucose statistics (mean/std/CV/%time-in-range), no learned representation -- a floor the embedding must clear to demonstrate value. "Prevalence" = positive-class prevalence (chance-level AP reference).

| Cohort | Task | N | N positive | N dropped | Prevalence | CGM-FM PR-AUC | Control PR-AUC | Beats control? | k-folds | CGM-FM fold scores | Control fold scores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0 | 0.311 | 0.913 +/- 0.072 | 0.906 +/- 0.087 | yes | 5 | [1.000, 0.867, 1.000, 0.833, 0.867] | [1.000, 0.917, 0.806, 0.806, 1.000] |
| cgmacros | insulin_resistance | 45 | 32 | 0 | 0.711 | 0.969 +/- 0.014 | 0.934 +/- 0.051 | yes | 5 | [0.976, 0.948, 0.958, 0.982, 0.982] | [0.948, 0.842, 0.976, 0.982, 0.924] |
| cgmacros | hyperlipidemia | 45 | 23 | 0 | 0.511 | 0.662 +/- 0.118 | 0.623 +/- 0.091 | yes | 5 | [0.593, 0.579, 0.593, 0.653, 0.893] | [0.668, 0.639, 0.745, 0.593, 0.469] |
| cgmacros | obesity | 45 | 23 | 0 | 0.511 | 0.845 +/- 0.092 | 0.708 +/- 0.107 | yes | 5 | [0.817, 0.893, 1.000, 0.754, 0.759] | [0.692, 0.893, 0.710, 0.686, 0.559] |
| shanghai | hypoglycemia | 112 | 18 | 0 | 0.161 | 0.519 +/- 0.064 | 0.492 +/- 0.177 | yes | 5 | [0.504, 0.570, 0.455, 0.614, 0.451] | [0.365, 0.612, 0.778, 0.297, 0.410] |
| shanghai | hyperlipidemia | 95 | 50 | 17 | 0.526 | 0.702 +/- 0.129 | 0.613 +/- 0.101 | yes | 5 | [0.474, 0.749, 0.816, 0.652, 0.817] | [0.535, 0.514, 0.732, 0.541, 0.741] |
| shanghai | obesity | 112 | 4 | 0 | 0.036 | 0.175 +/- 0.061 | 0.102 +/- 0.087 | yes | 4 | [0.250, 0.200, 0.167, 0.083] | [0.250, 0.043, 0.038, 0.077] |
| hall | diabetes | 57 | 19 | 0 | 0.333 | 0.706 +/- 0.165 | 0.723 +/- 0.141 | no | 5 | [0.575, 0.525, 1.000, 0.729, 0.700] | [0.607, 0.679, 1.000, 0.685, 0.643] |
| hall | glucotype_severe | 57 | 22 | 0 | 0.386 | 0.990 +/- 0.020 | 0.990 +/- 0.020 | no | 5 | [1.000, 1.000, 1.000, 0.950, 1.000] | [1.000, 1.000, 0.950, 1.000, 1.000] |
| hall | insulin_resistance | 42 | 20 | 15 | 0.476 | 0.718 +/- 0.164 | 0.749 +/- 0.180 | no | 5 | [0.771, 0.950, 0.793, 0.600, 0.476] | [1.000, 0.917, 0.625, 0.679, 0.525] |
| hall | hyperlipidemia | 56 | 20 | 1 | 0.357 | 0.470 +/- 0.071 | 0.479 +/- 0.099 | no | 5 | [0.590, 0.399, 0.510, 0.415, 0.433] | [0.371, 0.381, 0.455, 0.579, 0.611] |
| hall | obesity | 57 | 8 | 0 | 0.140 | 0.377 +/- 0.245 | 0.299 +/- 0.118 | yes | 5 | [0.226, 0.750, 0.200, 0.125, 0.583] | [0.292, 0.325, 0.143, 0.500, 0.236] |

**Overall task-averaged PR-AUC: 0.670** (control: 0.635, prevalence: 0.372, beats control on 8/12 tasks)

GlucoFM reference (their own 7-task/4-cohort protocol, task-averaged PR-AUC): **58.8**. Not yet apples-to-apples -- see research/scoreboard.md for caveats on label construction, N, and cohort/task overlap with GlucoFM's exact protocol.

## Integrity and artifacts

- Leakage check passed: 0 overlap between 3 eval cohorts and 266 subjects in 4 pretrain shards.
- Task populations, k, control PR-AUC and control fold scores identical to the 128-D eval of the same checkpoint: yes.
- `src/cgmfm/model.py` SHA-256 `5d75d69e2969e2ef0819fff6d2884c10fadc4e138e45ea96132852458188e2c3`.
- `research/scoreboard.md` unchanged: SHA-256 `09199707ede33c68b878a756e9de2fc5e760972b97d4ca065d649c308b76a731`.
- Eval log: `logs/b2_concat_a3rep1ckpt_eval.log`. Raw report: `models/eval/b2_concat_a3rep1ckpt/raw_eval_report.md`. Checkpoint not modified.
- Metrics rounded to three decimals by the harness. Completed the requested eval and stopped.
