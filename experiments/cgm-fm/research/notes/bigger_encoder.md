# Bigger A3 encoder

Date: 2026-10-17T10:57:35-07:00. Completed 150 epochs and all ten probe seeds. No commit or push.

**12-task mean PR-AUC: 0.701 ± 0.012**, **-0.005 vs A3’s 0.706 baseline**. Control: 0.668. Beats control on 7/12 tasks (seed-mean per task).

**Subject effective rank: 1.081**, versus A3 reference mean 1.054 on the same 144 subjects. PC1 carries 96.12% of variance; its squared correlation with mean glucose is 0.991.

## Configuration and training

- Encoder: 6 transformer layers, 256 hidden dimensions, 8 heads; A3 mask-token + hour + stream identity preserved.
- Feed-forward width stays at A3’s 256; dropout stays 0.1. Predictor stays 1 layer, 128 hidden, 4 heads, FF 256; TD heads unchanged.
- A learned 256→128 projection follows the online encoder and its EMA target. Both training losses and frozen probing use the projected 128-D latents. Original A3 uses identity here.
- Trainable parameters: **2,642,432** vs A3 **625,536** (4.22×). Online encoder including projection: **2,421,120**; all stored parameters including the frozen EMA encoder: **5,063,552**.
- Data: original big_ideas_lab, colas_2019, azt1d, manchester shards; 3,057 days, 266 subjects; no Shanghai T2D shard and no synthetic data.
- 150 epochs from scratch, seed 42, batch 128 (drop_last), AdamW lr 1e-4 / weight decay 1e-2, EMA 0.997, gradient clip 1.0, mask ratio 0.5–0.6, VICReg weights (0,0), num-workers 0. MPS FP32 / PyTorch 2.5.1.
- Best checkpoint: `models/checkpoints/bigger_encoder_s42/best.pt`, epoch **15** (zero-based), selected by minimum epoch-average training loss **0.056163**; `last.pt` is epoch 149.

The learned output projection changes the scale of the latent targets, so absolute training loss is not directly comparable with A3. Checkpoint selection uses training loss only, never probe results.

```text
Epoch 000 (16s) | loss 0.5386 (mcr 0.2658 td 0.2727 var 0.9469 [w=0.0000] cov 0.0014 [w=0.0000] | R_grad 0.0000)
Epoch 149 (8s) | loss 0.1295 (mcr 0.0827 td 0.0468 var 0.4142 [w=0.0000] cov 10.6925 [w=0.0000] | R_grad 0.0000)
```

## Evaluation

Unmodified probe/scoring protocol in `scripts/eval_harness.py`: cgmacros (45 subjects), shanghai_split (42), hall (57); probe seeds 0–9; StandardScaler fit within each training fold; balanced L2 logistic regression, C=1, max_iter=2000; 5 stratified subject folds (Shanghai obesity: 4). Mean is unweighted across 12 task means. ± values are population SD across probe seeds, not independent training replicates or confidence intervals. The original three A3 checkpoint reports supply the 0.706 comparison; their per-task data are stored to three decimals. Candidate scores are saved at full precision. Populations, folds and rounded control fold scores match all original reports.

| Cohort | Task | N | A3 mean | A3 s42 | Bigger mean ± SD | Δ vs A3 | Control |
|---|---|---:|---:|---:|---:|---:|---:|
| cgmacros | diabetes | 45 | 0.776 | 0.768 | 0.824 ± 0.041 | +0.047 | 0.840 |
| cgmacros | insulin_resistance | 45 | 0.956 | 0.957 | 0.947 ± 0.007 | -0.008 | 0.932 |
| cgmacros | hyperlipidemia | 45 | 0.649 | 0.583 | 0.552 ± 0.034 | -0.097 | 0.576 |
| cgmacros | obesity | 45 | 0.871 | 0.864 | 0.839 ± 0.034 | -0.032 | 0.701 |
| shanghai_split | hypoglycemia | 42 | 0.668 | 0.711 | 0.651 ± 0.059 | -0.017 | 0.728 |
| shanghai_split | hyperlipidemia | 37 | 0.729 | 0.731 | 0.672 ± 0.052 | -0.057 | 0.764 |
| shanghai_split | obesity | 42 | 0.510 | 0.594 | 0.542 ± 0.091 | +0.031 | 0.206 |
| hall | diabetes | 57 | 0.698 | 0.682 | 0.718 ± 0.046 | +0.021 | 0.696 |
| hall | glucotype_severe | 57 | 0.995 | 0.994 | 0.998 ± 0.004 | +0.003 | 0.990 |
| hall | insulin_resistance | 42 | 0.731 | 0.747 | 0.747 ± 0.032 | +0.016 | 0.767 |
| hall | hyperlipidemia | 56 | 0.504 | 0.501 | 0.562 ± 0.041 | +0.058 | 0.469 |
| hall | obesity | 57 | 0.390 | 0.377 | 0.358 ± 0.061 | -0.032 | 0.344 |
| **all** | **12-task mean** | | **0.706** | **0.709** | **0.701 ± 0.012** | **-0.005** | **0.668** |

Matched training-seed comparison: -0.008 vs A3 s42. A shared seed does not match initialization or RNG consumption when architecture changes.

| Probe seed | Bigger 12-task mean |
|---|---:|
| 0 | 0.719184 |
| 1 | 0.714480 |
| 2 | 0.683840 |
| 3 | 0.695316 |
| 4 | 0.680873 |
| 5 | 0.709222 |
| 6 | 0.702272 |
| 7 | 0.708358 |
| 8 | 0.694525 |
| 9 | 0.699937 |

## Embedding rank

All final rank measurements below use MPS for both the candidate and the A3 references. Primary effective rank is the covariance participation ratio, `(sum eigenvalues)^2 / sum(eigenvalues^2)`, matching `diag_rank_gate.py`. Embeddings are frozen EMA outputs, mean-pooled over 48 tokens and then all days per subject, centered without per-dimension scaling. Shanghai is filtered to the same 42 eval subjects before rank computation. Rank and PCA are descriptive, unsupervised diagnostics on eval subjects; PCA is not used by the probes.

| Checkpoint | Subjects | Effective rank | PC1 variance | PCs 90% | PCs 99% | PC1–mean glucose R² |
|---|---:|---:|---:|---:|---:|---:|
| a3_masktoken | 144 | 1.057 | 97.26% | 1 | 2 | 0.987 |
| a3_masktoken_rep1 | 144 | 1.060 | 97.11% | 1 | 2 | 0.994 |
| a3_masktoken_s42 | 144 | 1.046 | 97.74% | 1 | 2 | 0.989 |
| bigger_encoder_s42 | 144 | 1.081 | 96.12% | 1 | 2 | 0.991 |

Candidate covariance-entropy effective rank, `exp(-sum(p log p))`: 1.215 (a different definition; primary comparison above uses participation ratio).

| Cohort | Bigger rank | A3 rank range |
|---|---:|---:|
| cgmacros | 1.069 | 1.038–1.048 |
| shanghai_split | 1.063 | 1.041–1.054 |
| hall | 1.106 | 1.044–1.070 |

## Interpretation

**More capacity mainly preserves/refines the dominant one-dimensional glucose-level signal.** The effective rank rises only from A3’s matched-subject mean 1.054 to 1.081; PC1 still accounts for 96.12% of variance and tracks mean glucose at R²=0.991. One component still explains 90% and two explain 99%, exactly as in all three A3 references. Thus the 4.22× trainable parameter count does not produce a substantially higher-dimensional representation.

There is no aggregate probe improvement in this run: 0.700801 vs the requested 0.706 baseline (−0.005199), or −0.008166 vs the seed-42 A3 control. Gains on CGMacros diabetes and Hall hyperlipidemia are offset by losses on CGMacros hyperlipidemia/obesity and Shanghai hyperlipidemia. The evidence supports modest reshaping of the existing low-rank representation, not a demonstrated capacity benefit.

The evaluated checkpoint is the epoch-15 training-loss minimum, although training completed all 150 epochs and the final checkpoint is also saved. The conclusion applies to that A3-style selected checkpoint; the final-epoch representation was not evaluated.

One new training run cannot establish a capacity effect across training seeds. Probe-seed variation only measures fold sensitivity on these fixed cohorts; Shanghai obesity has only four positives.

## Reproduce and artifacts

```bash
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name bigger_encoder_s42 --epochs 150 --seed 42 --batch-size 128 \
  --lr 1e-4 --weight-decay 1e-2 --ema-momentum 0.997 \
  --vicreg-var-weight 0 --vicreg-cov-weight 0 --num-workers 0 --log-every 50 \
  --encoder-layers 6 --encoder-hidden 256 --encoder-heads 8 --encoder-ff 256 --device mps
.venv/bin/python -u scripts/eval_bigger_encoder.py --device mps
```

- This evaluation driver invokes the harness separately for seeds 0–9; commands, reports, logs and full-precision JSON are in `models/eval/bigger_encoder/`.
- Rank inputs: `models/eval/bigger_encoder/*_embeddings.npz`; outputs: `rank_metrics.json`, `summary.json`.
- Train logs: `logs/bigger_encoder_s42.log` and `logs/bigger_encoder_s42_stdout.log`.
- Leakage guard passed: 0 overlap with 266 pretrain subjects in the four original shards.
- Validation: old A3 state-dict keys, seeded initialization, encoding and losses are identical to pre-change code; legacy checkpoint strict loading passed. Bigger forward/backward, output dimension, projection gradients and EMA update passed.

| Artifact | SHA-256 |
|---|---|
| `models/checkpoints/bigger_encoder_s42/best.pt` | `33410d9b14d96e1cbc42241fa5d2935322e2f129a4f39526c6dedd0c4da45212` |
| `models/checkpoints/bigger_encoder_s42/last.pt` | `d2a1e2e5d7fcf743f7c40582bf695295edc870ddcb315331c36b07c46f573407` |
| `src/cgmfm/model.py` | `9e274086d684e6b252dc93de3ad424f34a45425394d3c8cca4ee996f8082e48b` |
| `scripts/pretrain_baseline.py` | `d434363b7758233fa3aa6b8302250b07ca83e30ce8f5f0f2d243a292a74c5d7b` |
| `scripts/eval_harness.py` | `ac3864c172a361689c41b5d761a164c8aa39254f9c99992dba65f00943a99ce6` |
| `scripts/eval_bigger_encoder.py` | `4f3f1cbf052f6161a1f34136b95ac84b45cb1e8eb9b2768d94093ba439b6d709` |
| `research/splits/shanghai_t2dm_v1.json` | `9e47d101a9d500f6f4379299e3983b9e78e457022aa90d496399bee7d0764e63` |
| `data/processed/big_ideas_lab.npz` | `aee4143166038cfde21971766a07a5d3291f4d13a1ed06df837a165f56de566b` |
| `data/processed/colas_2019.npz` | `733fb87e434d4f3ef8873af872e4b980e5a2a578b94a49035788111f7493a610` |
| `data/processed/azt1d.npz` | `8b0b57102865e2e1a57d1180cbf642b30fc33e2ae7b8a604abddb4fdd2637d2d` |
| `data/processed/manchester.npz` | `58c0a8938397b94f8df201d4ec4309427f3650f793a8065b20489d942fa66677` |
