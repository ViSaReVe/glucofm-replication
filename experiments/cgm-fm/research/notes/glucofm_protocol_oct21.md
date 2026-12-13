# CGM-FM on GlucoFM's protocol, 11 public cells (Oct 21, 2026)

Script: `scripts/eval_glucofm_protocol.py`. Results: `research/figures/glucofm_protocol_oct21.json`.
Checkpoints: `a3_masktoken_{s42,s0,s1}` (4 pretrain shards, no Shanghai, no eval-cohort subjects), averaged.

## Headline

On GlucoFM's labels and window-level scoring, over the 11 Table 3 cells whose data is public:

| Representation | 11-cell PR-AUC |
|---|---|
| GlucoFM (Table 3) | 55.4 |
| **CGM-FM v3 (ours)** | **54.1** |
| 8 glycemic statistics (ours) | 53.8 |
| MantisV2 (Table 3) | 53.7 |
| 6-statistic control (ours) | 53.7 |
| CGM-FM raw 128-D (ours) | 53.0 |
| CGM-JEPA, retrained by GlucoFM (Table 3) | 52.7 |
| CGMformer (Table 3) | 50.6 |

Reading:

1. Under their protocol we sit 1.3 points below GlucoFM and above every baseline they report. Fold-to-fold spread is 4 to 17 points per cell, so neither the gap to GlucoFM nor the lead over MantisV2 is resolvable at this sample size.
2. A 6-statistic control (mean, SD, CV, time below, in, above range) scores 53.7. That ties MantisV2 and beats CGM-JEPA and CGMformer. GlucoFM's paper does not report a hand-crafted baseline. Their benchmark does not yet show that learned CGM representations beat simple statistics, and neither does ours at window level (v3 beats the control by 0.4 points on average, and on 5 of 11 cells).
3. Our 0.7352 (12-task, subject-level, our labels) and GlucoFM's 58.8 (14 cells, window-level, their labels) are different measurements. The same frozen v3 features give 54.1 window-level and 61.7 subject-level on identical labels and windows. Averaging days per subject is worth about 7.6 points by itself. This matches GlucoFM's own multiday analysis (their CGMacros-Dexcom IR goes from 92.5 at K=1 to 95.6 at K=7).
4. Excluding Shanghai, whose evaluation cohort differs from theirs (see caveats), the 8 remaining cells give v3 61.9, GlucoFM 61.0, control 60.9.

## Per cell (window-level PR-AUC, %)

| Cohort | Task | Subjects | Windows | Class counts | Window prevalence | Control | 8-stat | Raw 128 | v3 | GlucoFM | CGM-JEPA | v3 subject-level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CGMacros | Diabetes (3-class) | 45 | 433 | 15/16/14 | (3-class) | 62.8 | 60.4 | 63.5 | 60.8 | 65.9 | 63.0 | 70.8 |
| CGMacros | Insulin resistance | 45 | 433 | 13/32 | 0.70 | 91.5 | 94.0 | 90.8 | 93.7 | 91.9 | 86.2 | 95.7 |
| CGMacros | Hyperlipidemia | 45 | 433 | 33/12 | 0.27 | 33.0 | 36.2 | 33.2 | 35.1 | 36.1 | 28.7 | 53.6 |
| CGMacros | Obesity | 45 | 433 | 22/23 | 0.51 | 66.0 | 71.4 | 70.7 | 73.5 | 64.9 | 55.5 | 84.7 |
| ShanghaiT2DM | Insulin resistance | 68 | 752 | 23/45 | 0.57 | 60.8 | 58.0 | 57.1 | 59.2 | 67.0 | 69.1 | 75.9 |
| ShanghaiT2DM | Hyperlipidemia | 80 | 805 | 55/25 | 0.29 | 31.6 | 27.9 | 32.7 | 30.8 | 33.5 | 37.4 | 34.3 |
| ShanghaiT2DM | Hypoglycemia | 100 | 1075 | 92/8 | 0.08 | 10.9 | 11.1 | 13.9 | 10.3 | 21.1 | 17.8 | 13.6 |
| Hall | Diabetes | 54 | 207 | 36/18 | 0.33 | 67.9 | 67.2 | 58.8 | 66.4 | 66.2 | 59.9 | 67.8 |
| Hall | Insulin resistance | 53 | 202 | 35/18 | 0.35 | 61.3 | 62.7 | 54.9 | 62.0 | 60.2 | 56.8 | 67.2 |
| Hall | Hyperlipidemia | 53 | 202 | 46/7 | 0.15 | 15.9 | 15.4 | 18.8 | 16.1 | 14.4 | 17.3 | 19.1 |
| Hall | Glucotype severe | 54 | 207 | 34/20 | 0.36 | 89.0 | 87.4 | 88.4 | 87.5 | 88.3 | 87.6 | 96.0 |

Where we trail GlucoFM: ShanghaiT2DM insulin resistance (-7.8), hypoglycemia (-10.8), CGMacros diabetes (-5.1).
Where we lead: CGMacros obesity (+8.6), insulin resistance (+1.8), Hall insulin resistance (+1.8), Hall hyperlipidemia (+1.7).

Several of GlucoFM's own cells sit near chance: Hall hyperlipidemia 14.4 against a prevalence of about 0.13 to 0.15. ShanghaiT2DM insulin resistance is 67.0 against 41/65 = 0.63.

## Protocol followed

- Labels from GlucoFM Appendix A:
  - CGMacros diabetes, 3-class by HbA1c (<5.7, 5.7 to 6.4, ≥6.5).
  - Insulin resistance: HOMA-IR > 2.9. Shanghai insulin is converted from pmol/L by dividing by 6.945.
  - Hyperlipidemia: TC ≥ 240, LDL ≥ 160 or TG ≥ 200 mg/dL. Shanghai lipids are converted from mmol/L (×38.67 for TC and LDL, ×88.57 for TG).
  - Obesity: BMI ≥ 30.
  - Hall insulin resistance: SSPG > 120, falling back to HOMA-IR > 2.9.
  - Hall diabetes: prediabetic or diabetic vs normal.
  - Hall glucotype: severe vs other.
- One representation per 24-hour window. Windows with a missing run of 1 hour or more are dropped.
- Scoring:
  - 10 iterations of 5-fold `StratifiedGroupKFold` by subject.
  - StandardScaler is fit on the training fold.
  - `LogisticRegression(lbfgs, max_iter=1000)`, L2, no class weights.
  - Each held-out window is scored; PR-AUC is computed per fold and averaged.
  - The 3-class task uses macro one-vs-rest PR-AUC.

## Known differences from GlucoFM (why this is a reconstruction, not a reproduction)

1. **Windows.** Ours are calendar days from our shards, so a gap near midnight discards a whole day. GlucoFM's windows come from gap-split segments. Hall keeps only 207 of 473 days here (GlucoFM: 7,090 h ≈ 295 days). CGMacros keeps 433 (GlucoFM Dexcom: 10,376 h ≈ 432 days).
2. **CGMacros sensors.** We use the Dexcom-primary trace only. GlucoFM also scores Libre windows from the same subjects. Our diabetes class counts are 15/16/14; theirs are 16/14/15.
3. **ShanghaiT2DM cohort.** GlucoFM pretrains on 44 T2DM subjects and evaluates 65 visit sessions. Their split is unpublished. We score all T2DM patients, one label set per patient (first visit). Our N is 68 to 100 per task; theirs is 65. This is valid for our checkpoints, which never saw Shanghai, but it is a different test set. Our encoder was pretrained on 5-minute data only. Shanghai is 15-minute data, and GlucoFM pretrained on it.
4. **Folds.** Ours, not theirs. Their seeds are unpublished.
5. **Stanford.** Its 3 cells are private and are absent here, so the 11-cell GlucoFM mean is 55.4, not 58.8.

## What this means for the plan

- **Benchmark eligibility.** Yes. On the protocol GlucoFM published, a CPU-trained 4-shard model sits inside the range of their table. We can report on their 11 public cells with the caveats above.
- **Main claim.** The bigger finding is that simple statistics match the learned baselines on this benchmark. Any claim that CGM-FM "beats GlucoFM" has to clear the control first, window by window.
- **Where to work.** The gap to GlucoFM is concentrated in ShanghaiT2DM, which is 15-minute T2DM data. That points to pretraining on T2DM and 15-minute data, and to segment-based windowing, before any architecture change.
- **What to fix in the protocol next:**
  - segment-anchored windows (recovers Hall and Colas days);
  - Libre windows for CGMacros;
  - visit-level ShanghaiT2DM sessions.
