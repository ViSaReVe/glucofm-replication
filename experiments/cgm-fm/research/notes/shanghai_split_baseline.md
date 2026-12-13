# A3 baseline on the split Shanghai eval cohort

- Date: 2026-10-16. No training: the three frozen A3 checkpoints, evaluated with the standard harness.
- Code: `exp/synth-augment` at `6636d33` ("Shanghai T2D 70/30 split and pretrain shard"). Split file `research/splits/shanghai_t2dm_v1.json` (SHA-256 `9e47d101…4e63`).
- Checkpoints: `models/checkpoints/a3_masktoken/best.pt`, `models/checkpoints/a3_masktoken_rep1/best.pt`, `models/checkpoints/a3_masktoken_s42/best.pt`. All three were pretrained on the four original shards and never saw Shanghai.
- Eval cohorts: `cgmacros shanghai_split hall`. `shanghai_split` is the Shanghai shard restricted to the split's eval side: 12 T1DM + 30 T2DM = 42 subjects. Every run logged `split filter: 42 eval subjects kept`.
- Leakage guard passed on all 30 runs (0 overlap, 266 subjects in 4 pretrain shards).
- Probe: harness default (StandardScaler + L2 logistic, C=1, balanced, StratifiedKFold(5)), probe seeds 0-9 via `--seed`. 3 checkpoints x 10 seeds = 30 harness runs. Raw reports and logs: `models/eval/shanghai_split_baseline/<checkpoint>_seed<k>.{md,log}`.

Command per run:

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/<checkpoint>/best.pt \
  --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --cohorts cgmacros shanghai_split hall --seed <k> --device mps \
  --out models/eval/shanghai_split_baseline/<checkpoint>_seed<k>.md
```

## New baseline: 12-task mean PR AUC

| Checkpoint | Mean ± SD over probe seeds 0-9 | Wins vs control (seed-mean per task) | Wins vs control, per-seed range | Seed 0 only |
|---|---|---|---|---|
| `a3_masktoken` | 0.701 ± 0.011 | 8/12 | 6-9 | 0.715 |
| `a3_masktoken_rep1` | 0.709 ± 0.010 | 8/12 | 6-10 | 0.724 |
| `a3_masktoken_s42` | 0.709 ± 0.011 | 7/12 | 5-9 | 0.708 |
| control | 0.668 ± 0.010 | | | 0.684 |

**A3 on the split benchmark: 0.706** (mean of the three checkpoints' seed-means), against **control 0.668**. Spread across checkpoints: 0.701-0.709.

These numbers replace the unsplit 12-task baseline for any run that uses Shanghai T2DM subjects in pretraining. They are not comparable with the unsplit numbers (A3 0.661 vs control 0.629 over probe seeds, `nested_c_probe.md`): the three Shanghai tasks have different subjects and different positive mixes. The nine CGMacros and Hall tasks are unchanged; their scores here equal the unsplit runs.

## Per task (mean ± SD over probe seeds)

| Cohort | Task | N | N positive | Prevalence | a3_masktoken | a3_masktoken_rep1 | a3_masktoken_s42 | A3 mean | Control | A3 beats control? |
|---|---|---|---|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0.311 | 0.762 ± 0.058 | 0.800 ± 0.057 | 0.768 ± 0.043 | 0.776 | 0.839 ± 0.041 | no |
| cgmacros | insulin_resistance | 45 | 32 | 0.711 | 0.953 ± 0.009 | 0.957 ± 0.012 | 0.957 ± 0.011 | 0.956 | 0.931 ± 0.013 | yes |
| cgmacros | hyperlipidemia | 45 | 23 | 0.511 | 0.679 ± 0.038 | 0.684 ± 0.037 | 0.583 ± 0.038 | 0.649 | 0.577 ± 0.042 | yes |
| cgmacros | obesity | 45 | 23 | 0.511 | 0.881 ± 0.028 | 0.868 ± 0.027 | 0.864 ± 0.035 | 0.871 | 0.701 ± 0.034 | yes |
| shanghai_split | hypoglycemia | 42 | 13 | 0.310 | 0.655 ± 0.050 | 0.640 ± 0.047 | 0.711 ± 0.052 | 0.668 | 0.728 ± 0.034 | no |
| shanghai_split | hyperlipidemia | 37 | 17 | 0.459 | 0.732 ± 0.040 | 0.723 ± 0.038 | 0.731 ± 0.045 | 0.729 | 0.764 ± 0.044 | no |
| shanghai_split | obesity | 42 | 4 | 0.095 | 0.386 ± 0.083 | 0.551 ± 0.105 | 0.594 ± 0.100 | 0.510 | 0.206 ± 0.041 | yes |
| hall | diabetes | 57 | 19 | 0.333 | 0.713 ± 0.035 | 0.698 ± 0.050 | 0.682 ± 0.049 | 0.698 | 0.696 ± 0.037 | yes |
| hall | glucotype_severe | 57 | 22 | 0.386 | 0.996 ± 0.005 | 0.996 ± 0.005 | 0.994 ± 0.005 | 0.995 | 0.990 ± 0.009 | yes |
| hall | insulin_resistance | 42 | 20 | 0.476 | 0.735 ± 0.050 | 0.710 ± 0.038 | 0.747 ± 0.025 | 0.731 | 0.767 ± 0.027 | no |
| hall | hyperlipidemia | 56 | 20 | 0.357 | 0.526 ± 0.058 | 0.485 ± 0.046 | 0.501 ± 0.060 | 0.504 | 0.469 ± 0.025 | yes |
| hall | obesity | 57 | 8 | 0.140 | 0.398 ± 0.045 | 0.396 ± 0.045 | 0.377 ± 0.064 | 0.390 | 0.344 ± 0.063 | yes |

## Reading

- **The Shanghai tasks changed character.**
  - **Hypoglycemia:** 10 of 13 positives are T1DM. The control (0.728) beats A3 (0.668), plausibly because its mean and time-below-70 features separate T1D from T2D directly.
  - **Hyperlipidemia:** the control also leads (0.764 vs 0.729).
  - **Obesity** (4 positives, prevalence 0.095): A3 scores 0.386-0.594 across checkpoints with seed SD 0.08-0.11, against a control of 0.206. It is the noisiest task. Its spread between checkpoints alone moves the 12-task mean by about 0.017.
- **Why the 12-task mean rose from 0.661 to 0.706:** the Shanghai tasks are easier or differently balanced on 42 subjects, mainly obesity (0.146 unsplit to 0.510 split) and hypoglycemia (0.535 to 0.668). Nothing about the model changed.
- **Noise floor for the next comparison:** seed SD of the 12-task mean is 0.010-0.011 per checkpoint, and the three checkpoints' seed-means span 0.008. A T2D-pretraining arm should be judged against 0.706 with paired seeds and probe seeds 0-9, and separately on the nine non-Shanghai tasks, where same-site transfer cannot help.
- **Reference for that separate read:** on the nine CGMacros and Hall tasks alone, A3 averages 0.730 against control 0.702 (means of the per-task values above).
