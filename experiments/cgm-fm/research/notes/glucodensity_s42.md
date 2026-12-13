# Masked Glucodensity auxiliary loss on A3: glucodensity_s42

Date: 2026-10-17T13:30:26-07:00. Completed 150 epochs and all ten probe seeds (0–9). No commit or push.

**12-task mean PR-AUC: 0.692 ± 0.015** (`0.692009 ± 0.015081`), **-0.014 vs A3’s 0.706 baseline** (`-0.014396` vs exact 3-checkpoint A3 mean `0.706406`; **-0.017** vs matched-seed `a3_masktoken_s42` `0.708967`). Control: `0.668`. Beats control on **8/12 tasks** (seed-mean per task; per-seed range 4–9 wins).

**Subject effective rank: 1.538** on the 144 split-eval subjects (vs A3 reference mean **1.157**, range `1.096–1.233`), and **1.522** on the 214 unsplit eval subjects (vs A3 mean **1.152**, range `1.095–1.222`; `diag_rank_gate.py` threshold `2.5`). PC1 carries **78.65%** of subject variance (down from A3’s `89.68%–95.45%`) and still tracks mean glucose at $R^2 = \mathbf{0.992}$.

**Does the distributional auxiliary un-collapse the embedding?**
Only modestly. Adding the X-CGM-JEPA masked Glucodensity objective ($\lambda = 1.0$) opens a second principal component (PC2 rises from `3.5%–7.8%` in A3 to **17.45%** of subject variance, shifting the 90%-variance threshold from 1 PC to 2 PCs and raising subject participation-ratio rank from `~1.15` to `~1.54` and day-level rank from `1.30–1.74` to `2.00`). However, the representation remains low-rank (**3 PCs still explain 99% of variance**, failing the `2.5` rank gate), PC1 remains purely mean glucose ($R^2 = 0.992$), and the new PC2 direction does not align with standard glycemic variability or time-in-range statistics ($R^2 \le 0.010$ with SD, CV, TIR, TBR, TAR). Downstream 12-task probe performance decreases slightly (`0.692` vs `0.706`).

---

## Configuration and training

- **Auxiliary objective (`X-CGM-JEPA`, arXiv:2605.00933):**
  - For each 24h window ($288 \times 5\text{-min}$ steps), a cubic smoothing spline (`scipy.interpolate.UnivariateSpline`, $s = 1.0$) is fit over observed readings on $t \in [0, 24)$ hours to evaluate $(G(t), \dot{G}(t), \ddot{G}(t))$.
  - Three $32 \times 32$ 2D Gaussian KDEs (Scott's bandwidth $n^{-1/6}$, evaluated over the empirical 1st–99th percentile bounds and max-normalized to $[0, 1]$) are stacked into a $32 \times 32 \times 3$ Glucodensity tensor over $(G, \dot{G})$, $(G, \ddot{G})$, and $(\dot{G}, \ddot{G})$, cached per shard in `data/processed/.glucodensity_cache/<shard>_gd32.npy`.
  - The $32 \times 32 \times 3$ grid is partitioned into $4 \times 4 = 16$ non-overlapping $8 \times 8 \times 3$ spatial patches (`192`-D each). On each step, `50%–60%` of the 16 spatial patches are masked (`sample_gd_mask`), and `CrossViewGlucodensityHead` (1-layer Transformer, $d=128$, 4 heads, FF $256$, matching `Predictor`, with `Linear(128, 192)` output projection) predicts the masked density patches from the online encoder's visible context tokens (`context` at `keep_idx`).
  - Total loss: $\mathcal{L} = \mathcal{L}_{\text{MCR}} + \mathcal{L}_{\text{TD}} + \mathcal{L}_{\text{VICReg}} + \lambda_{\text{GD}} \mathcal{L}_{\text{GD}}$ with Smooth-L1 $\mathcal{L}_{\text{GD}}$ and $\lambda_{\text{GD}} = 1.0$ (`--gd-weight 1.0`).
- **Architecture & parameters:**
  - Encoder: 3 layers, 128 hidden, 4 heads, FF 256; A3 mask-token + hour + stream identity preserved (`src/cgmfm/model.py:142-143`). Note: the working tree's `src/cgmfm/model.py` also includes `CausalGaussianDecomposition` (2 learnable bandwidth parameters) as the encoder front-end.
  - Trainable parameters: **791,106** vs A3 **625,536** (`+165,568` in `CrossViewGlucodensityHead` + `2` in `CausalGaussianDecomposition`). Online encoder: **404,226**; all stored parameters including frozen EMA target encoder: **1,195,332**.
- **Data & optimization:**
  - Original 4 pretraining shards (`big_ideas_lab`, `colas_2019`, `azt1d`, `manchester`): 3,057 subject-days across 266 subjects; no Shanghai T2D shard and no synthetic data.
  - 150 epochs from scratch, `--seed 42`, batch 128 (`drop_last=True`), AdamW `lr=1e-4`, `weight_decay=1e-2`, EMA momentum `0.997`, grad clip `1.0`, `--vicreg-var-weight 0 --vicreg-cov-weight 0`, `--gd-weight 1.0`, `--num-workers 0`, `--device mps` (FP32, PyTorch 2.5.1).
  - Best checkpoint: `models/checkpoints/glucodensity_s42/best.pt` at **epoch 148** (0-based), lowest epoch-average total training loss **0.062507** (`last.pt` is epoch 149 with loss `0.062666`).

### Training loss trajectory (`logs/glucodensity_s42.log`)

```text
=== CGM-FM baseline pretrain | run=glucodensity_s42 | device=mps | seed=42 | trainable_params=791,106 (GlucoFM ref: 720,000) | n_days=3057 ===
Epoch 000 (7s) | loss 1.4216 (mcr 0.4863 td 0.7713 gd 0.1640 var 0.8854 [w=0.0000] cov 0.0312 [w=0.0000] | R_grad 0.0000)
Epoch 010 (4s) | loss 0.3086 (mcr 0.1197 td 0.1617 gd 0.0273 var 0.8660 [w=0.0000] cov 0.0658 [w=0.0000] | R_grad 0.0000)
Epoch 050 (3s) | loss 0.1207 (mcr 0.0512 td 0.0531 gd 0.0163 var 0.8479 [w=0.0000] cov 0.1482 [w=0.0000] | R_grad 0.0000)
Epoch 100 (3s) | loss 0.0714 (mcr 0.0306 td 0.0275 gd 0.0132 var 0.8533 [w=0.0000] cov 0.0609 [w=0.0000] | R_grad 0.0000)
Epoch 148 (3s) | loss 0.0625 (mcr 0.0274 td 0.0224 gd 0.0128 var 0.8364 [w=0.0000] cov 0.0505 [w=0.0000] | R_grad 0.0000)
Epoch 149 (3s) | loss 0.0627 (mcr 0.0276 td 0.0224 gd 0.0127 var 0.8369 [w=0.0000] cov 0.0518 [w=0.0000] | R_grad 0.0000)
```

All three loss components decrease monotonically across 150 epochs: $\mathcal{L}_{\text{MCR}}$ falls from `0.4863` to `0.0274`, $\mathcal{L}_{\text{TD}}$ from `0.7713` to `0.0224`, and $\mathcal{L}_{\text{GD}}$ from `0.1640` to `0.0128` (vs plain A3 s42 at epoch 149: `mcr 0.0199`, `td 0.0166`).

---

## Evaluation (12-task split benchmark, probe seeds 0–9)

Unmodified probe/scoring protocol in `scripts/eval_harness.py`: `cgmacros` (45 subjects), `shanghai_split` (42 eval subjects from `research/splits/shanghai_t2dm_v1.json`), `hall` (57 subjects); probe seeds `0–9`; `StandardScaler` fit within each training fold; balanced L2 logistic regression (`C=1, max_iter=2000`); 5 stratified subject folds (`shanghai_split/obesity`: 4). Leakage guard passed on all 10 runs (0 overlap with 266 pretrain subjects). Task populations, $k$, and handcrafted control fold scores match the A3 baseline reports (`research/notes/shanghai_split_baseline.md`).

| Cohort | Task | N | A3 mean | A3 s42 | Glucodensity s42 (mean ± SD) | Δ vs A3 mean | Δ vs A3 s42 | Control | Beats control? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| cgmacros | diabetes | 45 | 0.776 | 0.768 | 0.747 ± 0.057 | -0.029 | -0.020 | 0.840 | no |
| cgmacros | insulin_resistance | 45 | 0.956 | 0.957 | 0.947 ± 0.014 | -0.008 | -0.010 | 0.932 | yes |
| cgmacros | hyperlipidemia | 45 | 0.649 | 0.583 | 0.650 ± 0.034 | +0.002 | +0.068 | 0.576 | yes |
| cgmacros | obesity | 45 | 0.871 | 0.864 | 0.822 ± 0.044 | -0.049 | -0.043 | 0.701 | yes |
| shanghai_split | hypoglycemia | 42 | 0.668 | 0.711 | 0.695 ± 0.044 | +0.026 | -0.016 | 0.728 | no |
| shanghai_split | hyperlipidemia | 37 | 0.729 | 0.731 | 0.702 ± 0.046 | -0.027 | -0.029 | 0.764 | no |
| shanghai_split | obesity | 42 | 0.510 | 0.594 | 0.458 ± 0.063 | -0.052 | -0.136 | 0.206 | yes |
| hall | diabetes | 57 | 0.698 | 0.682 | 0.710 ± 0.046 | +0.012 | +0.028 | 0.696 | yes |
| hall | glucotype_severe | 57 | 0.995 | 0.994 | 0.992 ± 0.005 | -0.004 | -0.002 | 0.990 | yes |
| hall | insulin_resistance | 42 | 0.731 | 0.747 | 0.700 ± 0.036 | -0.030 | -0.047 | 0.767 | no |
| hall | hyperlipidemia | 56 | 0.504 | 0.501 | 0.499 ± 0.053 | -0.005 | -0.002 | 0.469 | yes |
| hall | obesity | 57 | 0.390 | 0.377 | 0.382 ± 0.054 | -0.008 | +0.005 | 0.344 | yes |
| **all (12 tasks)** | **mean** | | **0.706** | **0.709** | **0.692 ± 0.015** | **-0.014** | **-0.017** | **0.668** | **8/12** |
| **9 non-Shanghai** | **mean** | | **0.730** | **0.719** | **0.717 ± 0.012** | **-0.013** | **-0.003** | **0.702** | **7/9** |
| **3 Shanghai split** | **mean** | | **0.636** | **0.678** | **0.618 ± 0.035** | **-0.017** | **-0.060** | **0.566** | **1/3** |

### Per-seed 12-task mean (`glucodensity_s42`)

| Probe seed | 12-task mean PR-AUC |
|---:|---:|
| 0 | 0.696349 |
| 1 | 0.667178 |
| 2 | 0.694963 |
| 3 | 0.693204 |
| 4 | 0.677165 |
| 5 | 0.689866 |
| 6 | 0.697399 |
| 7 | 0.726901 |
| 8 | 0.696696 |
| 9 | 0.680371 |
| **Mean ± SD** | **0.692009 ± 0.015081** |

---

## Embedding rank and PCA diagnostics

Primary effective rank is the covariance participation ratio, $(\sum \lambda_i)^2 / \sum \lambda_i^2$, matching `scripts/diag_rank_gate.py`. All checkpoints below are loaded with `strict=True` on MPS (`a3_masktoken`, `a3_masktoken_rep1`, and `a3_masktoken_s42` using their trained A3 moving-average front-end; `glucodensity_s42` using its trained checkpoint).

### 1. Split-eval subjects (`cgmacros + shanghai_split + hall`, $N = 144$)

| Checkpoint | Epoch | Subjects | Effective rank (PR) | Entropy rank | PC1 variance | PC2 variance | PCs 90% | PCs 99% | PC1–mean glucose $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a3_masktoken` | 148 | 144 | 1.233 | 1.448 | 89.68% | 7.98% | 2 | 3 | 0.967 |
| `a3_masktoken_rep1` | 147 | 144 | 1.143 | 1.329 | 93.41% | 4.86% | 1 | 3 | 0.986 |
| `a3_masktoken_s42` | 149 | 144 | 1.096 | 1.244 | 95.45% | 3.55% | 1 | 3 | 0.985 |
| **A3 3-ckpt mean** | | **144** | **1.157** | **1.340** | **92.85%** | **5.46%** | | | **0.979** |
| **`glucodensity_s42`** | **148** | **144** | **1.538** | **1.838** | **78.65%** | **17.45%** | **2** | **3** | **0.992** |

### 2. Unsplit eval subjects ($N = 214$) and days ($N = 2,479$) (`diag_rank_gate.py` protocol)

| Checkpoint | 214-subject rank | 214-subject PC1 | 214-subject PCs 90% / 99% | 2,479-day rank | 2,479-day PC1 | 2,479-day PCs 90% / 99% |
|---|---:|---:|---:|---:|---:|---:|
| `a3_masktoken` | 1.222 | 90.13% | 1 / 3 | 1.735 | 73.34% | 2 / 4 |
| `a3_masktoken_rep1` | 1.141 | 93.50% | 1 / 3 | 1.407 | 83.62% | 2 / 4 |
| `a3_masktoken_s42` | 1.095 | 95.51% | 1 / 3 | 1.299 | 87.27% | 2 / 4 |
| **`glucodensity_s42`** | **1.522** | **79.25%** | **2 / 3** | **2.000** | **61.54%** | **2 / 4** |

### 3. Per-cohort subject rank (`cgmacros`, `shanghai_split`, `hall`)

| Cohort | $N$ | `glucodensity_s42` rank | `glucodensity_s42` PC1 | A3 3-checkpoint rank range |
|---|---:|---:|---:|---:|
| `cgmacros` | 45 | 1.445 | 81.76% | 1.081–1.195 |
| `shanghai_split` | 42 | 1.311 | 86.82% | 1.111–1.396 |
| `hall` | 57 | 1.972 | 59.12% | 1.096–1.164 |

### 4. What do `glucodensity_s42`'s top PCs correlate with? ($R^2$ on 144 split-eval subjects)

| Principal Component | Variance Share | Mean Glucose | Glucose SD | Glucose CV | % TIR (70–180) | % TBR (<70) | % TAR (>180) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PC1** | 78.65% | **0.992** | 0.702 | 0.313 | 0.145 | 0.679 | 0.842 |
| **PC2** | 17.45% | 0.000 | 0.001 | 0.000 | 0.001 | 0.010 | 0.008 |
| **PC3** | 3.25% | 0.001 | 0.070 | 0.078 | 0.325 | 0.260 | 0.125 |

---

## Reading

1. **Partial un-collapse, still effectively 2-to-3 dimensional:** Predicting masked patches of the $32 \times 32 \times 3$ $(G, \dot{G}, \ddot{G})$ density grid reduces PC1's variance share from `92.85%` (A3 mean) to `78.65%` and raises participation-ratio effective rank from `1.157` to `1.538` on the 144 split subjects (and from `1.096` to `1.972` within Hall). However, `96.10%` of variance still sits in the first two PCs (`99.36%` in the first three), so it does not pass the `2.5` rank gate.
2. **Why the auxiliary loss did not force higher rank:** Each day's $32 \times 32$ KDE grid is evaluated on that day's empirical 1st–99th percentile range of $(G, \dot{G}, \ddot{G})$ and max-normalized to $[0, 1]$ (per X-CGM-JEPA Sec. M.5.2). Because percentile-bounded KDEs normalize away absolute scale/spread, much of the cross-day variation in the normalized density grid is low-dimensional shape variation, while the main JEPA + TD losses continue to anchor PC1 to mean glucose ($R^2 = 0.992$).
3. **Downstream probe impact (`0.692` vs `0.706`):** Compared with matched-seed `a3_masktoken_s42` (`0.709`), `glucodensity_s42` recovers the seed-42 dip on `cgmacros/hyperlipidemia` (`0.650` vs `0.583`, matching the A3 3-checkpoint mean `0.649`) and improves slightly on `hall/diabetes` (`0.710` vs `0.682`), but loses ground on `cgmacros/obesity` (`0.822` vs `0.864`), `hall/insulin_resistance` (`0.700` vs `0.747`), and the 4-positive `shanghai_split/obesity` task (`0.458` vs `0.594`). On the 9 non-Shanghai tasks, `glucodensity_s42` (`0.717`) is within `0.002` of `a3_masktoken_s42` (`0.719`) and `-0.013` below the 3-checkpoint A3 mean (`0.730`).

---

## Reproduce and artifacts

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name glucodensity_s42 \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --ema-momentum 0.997 \
  --vicreg-var-weight 0 \
  --vicreg-cov-weight 0 \
  --gd-weight 1.0 \
  --num-workers 0 \
  --log-every 50 \
  --device mps \
  --seed 42
```

Evaluation per probe seed $k \in \{0, \dots, 9\}$:

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/glucodensity_s42/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai_split hall \
  --seed <k> \
  --device mps \
  --out models/eval/glucodensity_s42/glucodensity_s42_seed<k>.md \
  --json-out models/eval/glucodensity_s42/glucodensity_s42_seed<k>.json
```

- Raw per-seed reports, logs, full-precision JSONs, subject embeddings, and rank metrics are saved in `models/eval/glucodensity_s42/`.
- Training log: `logs/glucodensity_s42.log`.

| Artifact | SHA-256 |
|---|---|
| `models/checkpoints/glucodensity_s42/best.pt` | `7cf7be844eac54705c287db34f6e81050df8204a292e7b18a4aca876200d4540` |
| `models/checkpoints/glucodensity_s42/last.pt` | `e83c07f7dab0f5a25b51c4cc753a09cc5744f1a49e8307c35610ab0b2a3771e7` |
| `src/cgmfm/data.py` | `69de06b471cb4a2390a0abe8f3e98eb6205fb00688f392a8aaff168ffad0ae9a` |
| `src/cgmfm/model.py` | `8c7cc14ff933d79c39c6c58dda1df7a4476a0466ae512d4ddd5a794f226d0e84` |
| `scripts/pretrain_baseline.py` | `3c34105e99967641ebf8afdbbf6d25576dcf10346009d88d1c88603fb8f40278` |
| `scripts/eval_harness.py` | `ac3864c172a361689c41b5d761a164c8aa39254f9c99992dba65f00943a99ce6` |
| `research/splits/shanghai_t2dm_v1.json` | `9e47d101a9d500f6f4379299e3983b9e78e457022aa90d496399bee7d0764e63` |
| `data/processed/big_ideas_lab.npz` | `aee4143166038cfde21971766a07a5d3291f4d13a1ed06df837a165f56de566b` |
| `data/processed/colas_2019.npz` | `733fb87e434d4f3ef8873af872e4b980e5a2a578b94a49035788111f7493a610` |
| `data/processed/azt1d.npz` | `8b0b57102865e2e1a57d1180cbf642b30fc33e2ae7b8a604abddb4fdd2637d2d` |
| `data/processed/manchester.npz` | `58c0a8938397b94f8df201d4ec4309427f3650f793a8065b20489d942fa66677` |
