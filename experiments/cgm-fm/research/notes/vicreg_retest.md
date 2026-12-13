# VICReg re-test on A3: vicreg_retest_s0

Status: **run 2026-10-16.** Rank gate passed (subject-level effective rank 16.1 vs A3's 1.1-1.2), but the seed-0 harness scored **0.568** (4/12 wins), against A3 0.677 and control 0.635. Turning VICReg on at (5, 0.3) undoes the collapse and loses about 0.1 PR AUC.

## Why

The A3 embedding is close to one-dimensional: subject-level effective rank 1.1-1.3, with PC1 carrying 90-96% of variance and matching mean glucose at R² 0.96-0.98 (`research/notes/day_agg.md`, `research/notes/rank_diag.md`). A1 turned VICReg off (weights 0, 0), the term meant to keep representations from collapsing. This tests whether turning it back on raises the rank, and only if it does, whether the probe score moves.

## Config

- Code: `exp/synth-augment` (A3 model code `84a4bfb`, with `--seed` and the provenance guard). **No training-code change**: VICReg weights and the seed are existing flags (`scripts/pretrain_baseline.py:108-112`). VICReg acts on the online encoder's 48-token mean per day (`src/cgmfm/model.py:233-235`), the same pooling `encode()` uses at eval (which runs on the EMA target encoder).
- VICReg starting point: **variance 5, covariance 0.3**, the stronger of A1's two VICReg-on settings.
  - A1 `a1_vicreg_5_03` (pre-A3 code, commit `f0ed624`): 0.603, 5/12, R_grad 5.49 -> 9.36.
  - The other A1 setting, (1, 0.05), scored 0.597, 4/12, R_grad 1.29 -> 1.94.
  - Both are below A1's VICReg-off 0.631 on the old harness with one probe seed. The re-baselined default (25, 1) had R_grad 44.7, with VICReg dominating the gradient.
  - (5, 0.3) is chosen because it is the higher-scoring of the two and applies more anti-collapse pressure, giving the rank gate its best chance.
- Everything else as A3: four shards (3,057 subject-days), 150 epochs, batch 128, lr 1e-4, weight decay 1e-2, EMA 0.997, num-workers 0, MPS. **Seed 0** (new; A3 runs were unseeded or seed 42).

Command, as a diff against `a3_masktoken` (`research/notes/a3_masktoken.md`):

```diff
 .venv/bin/python -u scripts/pretrain_baseline.py \
   --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
-  --run-name a3_masktoken \
+  --run-name vicreg_retest_s0 \
   --epochs 150 \
   --batch-size 128 \
   --lr 1e-4 \
   --weight-decay 1e-2 \
   --ema-momentum 0.997 \
-  --vicreg-var-weight 0 \
-  --vicreg-cov-weight 0 \
+  --vicreg-var-weight 5 \
+  --vicreg-cov-weight 0.3 \
   --num-workers 0 \
   --log-every 50 \
-  --device mps
+  --device mps \
+  --seed 0
```

## Rank gate (before any harness run)

`scripts/diag_rank_gate.py` (new; no labels, no probe) embeds every eval-cohort day and subject with the candidate and the three A3 checkpoints, and reports effective rank (participation ratio), PC1's share of variance, and PCs for 90% / 99%, at subject and day level.

- **Pass:** candidate subject-level effective rank ≥ **2.5**, about twice A3's 1.1-1.3. Fixed now, before seeing results.
- **Fail:** stop, report the spectrum, no harness run.

```bash
.venv/bin/python -u scripts/diag_rank_gate.py \
  --checkpoint models/checkpoints/vicreg_retest_s0/best.pt \
  --reference-checkpoints models/checkpoints/a3_masktoken/best.pt models/checkpoints/a3_masktoken_rep1/best.pt models/checkpoints/a3_masktoken_s42/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --device mps
```

## Harness eval (only if the gate passes)

Standard harness, seed 0, same protocol as A3. Compared with A3 0.677 (seed-0 harness) and control 0.635.

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/vicreg_retest_s0/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai hall \
  --seed 0 \
  --device mps \
  --out models/checkpoints/vicreg_retest_s0/raw_eval_report.md
```

Comparison caveat, to keep in view when reading the result: at probe seed 0 the three A3 checkpoints span 0.659-0.681, but averaged over probe seeds 0-9 they score 0.660-0.663 (`research/notes/nested_c_probe.md`). One seed-0 harness number is therefore within probe-split noise of A3 unless it moves by more than about 0.02. A probe-seed average for this checkpoint (for example via `scripts/diag_rank.py`, whose raw 128-D arm is the harness probe over seeds 0-9) would give a fairer comparison with A3's 0.661.

## Results

### Training

Exit 0; run header `seed=0`, n_days 3,057. Saved args: VICReg (5.0, 0.3), seed 0, 150 epochs. Best checkpoint `models/checkpoints/vicreg_retest_s0/best.pt` = epoch 149 (lowest total loss 1.8666). Log `logs/vicreg_retest_s0.log`.

| Epoch | Total | MCR | TD | VICReg var (weighted) | VICReg cov (weighted) | R_grad |
|---|---|---|---|---|---|---|
| 0 | 5.256 | 0.482 | 0.806 | 3.653 | 0.316 | 5.77 |
| 10 | 2.421 | 0.168 | 0.392 | 1.172 | 0.690 | 2.51 |
| 50 | 2.032 | 0.436 | 0.819 | 0.215 | 0.563 | 11.05 |
| 100 | 1.942 | 0.466 | 0.834 | 0.135 | 0.507 | 10.46 |
| 149 | 1.867 | 0.469 | 0.808 | 0.112 | 0.478 | 9.66 |

For comparison, A3 seed 42 at the same epochs: MCR 0.133 / 0.048 / 0.024, TD 0.190 / 0.048 / 0.022 (epochs 10 / 50 / 100).

- MCR and TD fall early (0.17 and 0.39 at epoch 10), then climb back to near their starting values by epoch 50 and stay there, while the VICReg variance term is driven down. From epoch 50 the VICReg gradient on the final encoder layer is about 10x the JEPA gradient (R_grad 9.7-11.1).
- The JEPA losses are measured against EMA-target latents whose spread VICReg is increasing, so their scale is not comparable with A3's. Still, the predictor is not getting better at its task after epoch 10.

### Rank gate

`scripts/diag_rank_gate.py`, threshold 2.5 fixed in advance. Log `logs/vicreg_retest_s0_rank_gate.log`. **GATE PASS.**

| Checkpoint | VICReg | Level | N | Effective rank | PC1 share | PCs 90% | PCs 99% |
|---|---|---|---|---|---|---|---|
| vicreg_retest_s0 | (5, 0.3) | subjects | 214 | **16.10** | 0.171 | 35 | 68 |
| vicreg_retest_s0 | (5, 0.3) | days | 2,479 | 38.96 | 0.078 | 51 | 79 |
| a3_masktoken | (0, 0) | subjects | 214 | 1.22 | 0.901 | 1 | 3 |
| a3_masktoken | (0, 0) | days | 2,479 | 1.74 | 0.733 | 2 | 4 |
| a3_masktoken_rep1 | (0, 0) | subjects | 214 | 1.14 | 0.935 | 1 | 3 |
| a3_masktoken_rep1 | (0, 0) | days | 2,479 | 1.41 | 0.836 | 2 | 4 |
| a3_masktoken_s42 | (0, 0) | subjects | 214 | 1.09 | 0.955 | 1 | 3 |
| a3_masktoken_s42 | (0, 0) | days | 2,479 | 1.30 | 0.873 | 2 | 4 |

The A3 subject-level ranks reproduce `research/notes/day_agg.md` (1.2, 1.1, 1.1).

### Harness

Seed 0, standard protocol; leakage guard passed; task populations, k, and control scores identical to A3. Log `logs/vicreg_retest_s0_eval.log`, raw report `models/checkpoints/vicreg_retest_s0/raw_eval_report.md`.

**Overall: 0.568, beats control on 4/12** (control 0.635). Against the A3 seed-0 harness numbers: 0.677, 0.681, 0.659 (mean 0.672): **-0.104 vs the A3 mean, -0.109 vs 0.677.**

| Cohort | Task | Control | A3 | A3 rep1 | A3 s42 | A3 mean | VICReg s0 | VICReg − A3 mean | Beats control? |
|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 0.906 | 0.776 | 0.818 | 0.758 | 0.784 | 0.629 | -0.155 | no |
| cgmacros | insulin_resistance | 0.934 | 0.949 | 0.964 | 0.966 | 0.960 | 0.957 | -0.003 | yes |
| cgmacros | hyperlipidemia | 0.623 | 0.756 | 0.737 | 0.593 | 0.695 | 0.617 | -0.078 | no |
| cgmacros | obesity | 0.708 | 0.900 | 0.868 | 0.871 | 0.880 | 0.653 | -0.227 | no |
| shanghai | hypoglycemia | 0.492 | 0.589 | 0.505 | 0.623 | 0.572 | 0.304 | -0.268 | no |
| shanghai | hyperlipidemia | 0.613 | 0.649 | 0.673 | 0.688 | 0.670 | 0.687 | +0.017 | yes |
| shanghai | obesity | 0.102 | 0.092 | 0.145 | 0.154 | 0.130 | 0.143 | +0.013 | yes |
| hall | diabetes | 0.723 | 0.687 | 0.748 | 0.692 | 0.709 | 0.604 | -0.105 | no |
| hall | glucotype_severe | 0.990 | 1.000 | 0.990 | 0.990 | 0.993 | 0.918 | -0.075 | no |
| hall | insulin_resistance | 0.749 | 0.765 | 0.776 | 0.757 | 0.766 | 0.563 | -0.203 | no |
| hall | hyperlipidemia | 0.479 | 0.548 | 0.530 | 0.462 | 0.513 | 0.407 | -0.106 | no |
| hall | obesity | 0.299 | 0.410 | 0.417 | 0.354 | 0.394 | 0.330 | -0.064 | yes |

## Reading

- **The drop is far outside noise.** -0.104 on the 12-task mean is about 5x the spread of the three A3 seed-0 numbers (0.022) and about 7x the probe-split SE (about 0.015, `architecture-diagnosis.md` §1.9). It is worse on 10 of 12 tasks, with the largest losses on Shanghai hypoglycemia (-0.268), CGMacros obesity (-0.227), Hall insulin resistance (-0.203) and CGMacros diabetes (-0.155).
- **Higher rank is not better representations here.** VICReg at (5, 0.3) raised subject-level rank 13x and spread variance over 35 PCs for 90%, but the JEPA losses stopped improving after epoch 10 while VICReg's gradient grew to about 10x the JEPA gradient. The spread looks imposed by the regularizer rather than learned from glucose structure. The collapse of A3 is therefore not the bottleneck in the sense this run could test.
- **What this does not rule out.** A weaker weight that keeps R_grad near 1, such as A1's (1, 0.05) at R_grad 1.3-1.9, might add some spread without stalling the JEPA objective. This run was one seed at one setting. A probe-seed average was not run; given the size of the drop, it would not change the conclusion.
- **Training-loss checkpoint selection** picked epoch 149 because the VICReg terms keep falling; with VICReg on, the total loss is dominated by the regularizer and is a poor selection signal.
