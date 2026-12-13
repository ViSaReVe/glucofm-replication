# CGM-FM vs. State of the Art — Scoreboard

Updated after every training/eval iteration. **This file is the source of truth for the standing checkpoint, its scores, and the full task table.** `README.md` repeats only the summary line and links here. `research/notes/eval_results_*.md` is raw per-run output.

## Standing checkpoint

**A3: `a3_masktoken` and `a3_masktoken_rep1`** (commit `84a4bfb`, two unseeded runs of the same config) — 0.677 and 0.681 task-averaged PR-AUC on 12 tasks / 3 cohorts (CGMacros, Shanghai, Hall), two-run mean **0.679**; a seed-42 diagnostic run scored 0.659, a 0.022 range across three runs (see Seed variance note), versus 0.635 for the hand-crafted control, beating the control on 9 and 10 of 12 tasks. No synthetic augmentation. Reports: `research/notes/a3_masktoken.md`, `research/notes/a3_masktoken_rep1.md`. This is not GlucoFM's 7-task / 4-cohort protocol, whose reported average is 58.8 on a ×100 scale.

The previous standing checkpoint, `baseline_v9_hallheldout` (0.646 vs control 0.624, 6 of 12), was scored on the old harness, which counted unknown labels as negatives. It is not comparable with the numbers above; see Iteration 12.

The training script's default loss adds VICReg at variance weight 25 and covariance weight 1 (`src/cgmfm/model.py`, `scripts/pretrain_baseline.py`). This log does not record the VICReg flags used for `baseline_v9_hallheldout`. A run is VICReg-off only when both weights are passed as 0. Every run from A1 (Iteration 13) onward passes VICReg (0, 0) explicitly, including both standing A3 runs. There is no Gaussian bandwidth parameter in the model or the training script.

Two-run mean of `a3_masktoken` and `a3_masktoken_rep1`, three decimals (exact halves rounded up), with the two runs' values in parentheses. The control is identical in both runs (mean ± fold std). "Beats control?" compares the two-run mean with the control; on `glucotype_severe` the second run ties the control.

| Cohort | Task | N | N positive | CGM-FM PR-AUC (two-run mean) | Control PR-AUC | Beats control? |
|---|---|---|---|---|---|---|
| cgmacros | diabetes | 45 | 14 | 0.797 (0.776 / 0.818) | 0.906 ± 0.087 | no |
| cgmacros | insulin_resistance | 45 | 32 | 0.957 (0.949 / 0.964) | 0.934 ± 0.051 | yes |
| cgmacros | hyperlipidemia | 45 | 23 | 0.747 (0.756 / 0.737) | 0.623 ± 0.091 | yes |
| cgmacros | obesity | 45 | 23 | 0.884 (0.900 / 0.868) | 0.708 ± 0.107 | yes |
| shanghai | hypoglycemia | 112 | 18 | 0.547 (0.589 / 0.505) | 0.492 ± 0.177 | yes |
| shanghai | hyperlipidemia | 95 | 50 | 0.661 (0.649 / 0.673) | 0.613 ± 0.101 | yes |
| shanghai | obesity | 112 | 4 | 0.119 (0.092 / 0.145) | 0.102 ± 0.087 | yes |
| hall | diabetes | 57 | 19 | 0.718 (0.687 / 0.748) | 0.723 ± 0.141 | no |
| hall | glucotype_severe | 57 | 22 | 0.995 (1.000 / 0.990) | 0.990 ± 0.020 | yes |
| hall | insulin_resistance | 42 | 20 | 0.771 (0.765 / 0.776) | 0.749 ± 0.180 | yes |
| hall | hyperlipidemia | 56 | 20 | 0.539 (0.548 / 0.530) | 0.479 ± 0.099 | yes |
| hall | obesity | 57 | 8 | 0.414 (0.410 / 0.417) | 0.299 ± 0.118 | yes |

## Older 7-task / 2-cohort slice

Not the standing result. The row labels below are historical. Do not read a row marked bold inside this table as the current best.


| Model | CGMacros-Diabetes | CGMacros-IR | CGMacros-Hyperlip. | CGMacros-Obesity | Task-avg (7 tasks, 2 cohorts) | GlucoFM's own 8-cell avg |
|---|---|---|---|---|---|---|
| **GlucoFM** (Google, reported) | 65.9 | 67.0 | — (not a GlucoFM task) | — (not a GlucoFM task) | 66.5 (2-task, their cells only) | **58.8** |
| CGMformer (reported, GlucoFM's baseline) | 63.3 | 54.8 | — | — | 59.1 | 54.1 |
| GluFormer-base (reported) | 62.9 | 56.5 | — | — | 59.7 | 52.3 |
| CGM-JEPA (reported) | 63.0 | **69.1** | — | — | 66.1 | 54.7 |
| **CGM-FM baseline_v0** (iteration 1, Shanghai-contaminated eval) | 73.0 | 96.7 | 56.2 | 87.3 | 78.3 (4-task, contaminated) | not measured on their protocol |
| **CGM-FM v2_cleansplit** (iteration 3, clean held-out eval) | 82.9 | 96.7 | 53.9 | 85.2 | 62.3 (7-task, 2 cohorts) | not measured on their protocol |
| CGM-FM v5_synthetic_finetune (iteration 6) | 87.9 | 97.4 | 54.8 | 85.2 | 63.3 (7-task, 2 cohorts) | not measured on their protocol |
| CGM-FM v7_synthetic_v3_finetune (iteration 8, best on this 2-cohort slice at the time) | 90.1 | 97.1 | 54.4 | 89.4 | 64.2 (7-task, 2 cohorts) | not measured on their protocol |
| *Trivial control* (hand-crafted glucose stats, no learned model) | 90.6 | 93.4 | 62.3 | 70.8 | *61.6 (7-task, 2 cohorts)* | — |

## Read this table correctly — do not quote the raw numbers as a win

1. **Not apples-to-apples yet.** GlucoFM's "Diabetes"/"IR" task label construction is not confirmed
   identical to ours (we use A1c>=6.5 / HOMA-IR>=2.5 threshold labels; their exact clinical
   criteria weren't recoverable from the paper text we extracted). Hyperlipidemia/Obesity are
   CGM-FM-added tasks, not in GlucoFM's original 7.
2. **N=45, wide confidence intervals** (up to +/-0.15 PR-AUC on some tasks) — GlucoFM likely
   evaluates on more subjects/days per cohort.
3. **The standing comparison is the 12-task table above**, not this 2-cohort slice and not iteration 6. Iteration 6 was the first time a 7-task average cleared the control on that narrower slice.

## What "beating GlucoFM" will actually require, in order
1. CGM-FM's embedding beats the handcrafted-stats control by a clear margin, consistently,
   across tasks and cohorts. The standing A3 runs clear the control on 9 and 10 of 12 tasks (see the table above). CGMacros diabetes stays below the control in both runs and single tasks still swing between runs, so that is not yet consistent.
2. CGM-FM is evaluated on GlucoFM's actual 7 tasks / 4 cohorts with matched label construction
   (we currently have partial data for CGMacros, Shanghai, Hall; Stanford cohort unidentified).
3. CGM-FM's task-averaged PR-AUC on that matched protocol exceeds 58.8.
4. Ideally: also win the two cells GlucoFM itself loses (Hall-Diabetes vs CGMformer 68.1,
   CGMacros-IR vs CGM-JEPA 69.1) as a credible, specific claim rather than only an average.

## Iteration log
- **Iteration 1** (`baseline_v0`, 120 epochs, 78,526 pretraining hrs / 435 subjects,
  RTX 4090): task-avg 78.3 on 4 CGMacros tasks, **loses to trivial control (79.3) overall,
  and on 2/4 individual tasks**. Does not clear bar 1 above.
- **Iteration 2** (`baseline_v1_longtrain`, same data, 600 epochs planned, killed at epoch 128):
  loss plateaued at ~0.069 by epoch ~100-120, barely below the 120-epoch run's 0.071. **More
  epochs alone does not close the gap** — ruled out as the fix.
- **Iteration 3** (`baseline_v2_cleansplit`, 150 epochs, methodologically clean 67,860 hrs /
  323 subjects — big_ideas_lab+hall_2018+colas_2019+azt1d+manchester only, BOTH eval cohorts
  (CGMacros, Shanghai) held fully out): 7-task avg across 2 cohorts = 62.3, control = 61.6 —
  essentially tied, beats control on only 3/7 tasks. **Diagnosed the real problem**: checked
  embedding diagnostics (effective rank, pairwise cosine similarity) and found partial
  representation collapse — effective rank 9 of 128 dims (99% variance), mean pairwise cosine
  similarity 0.80 across random subject-days. The encoder is satisfying the JEPA masked-latent
  loss via a near-constant shortcut instead of spreading information across the embedding —
  textbook JEPA/self-supervised collapse, and it explains why probing barely beats trivial
  glucose statistics (the ~9 live dimensions are likely capturing similar coarse info to
  mean/std).
- **Iteration 4** (`baseline_v3_vicreg`, VICReg var_weight=25, cov_weight=1): collapse
  diagnostics fully fixed (effective rank 9->67/128, cosine sim 0.80->0.18) but 7-task avg
  **dropped** 0.623 -> 0.600, still 3/7 beats-control.
- **Iteration 5** (`baseline_v4_vicreg_light`, var_weight=5, cov_weight=0.3 -- lighter touch):
  collapse diagnostics similarly fixed (rank 71/128, cosine sim 0.14) but 7-task avg **dropped
  further** to 0.587, still 3/7 beats-control.
- **Conclusion from iterations 3-5: representation collapse, while real and now fixable, was
  NOT the bottleneck limiting downstream performance.** Fixing it (at two different regularizer
  strengths) did not improve — and mildly hurt — task performance. Best result so far remains
  **iteration 3 / `baseline_v2_cleansplit` (predates VICReg), 0.623 task-avg**, best as of this entry only. VICReg stays in the codebase. The constructor and CLI defaults remain var weight 25 and cov weight 1; weights of 0 are an override, not the default.
- **A caution about all these deltas**: per-task PR-AUC standard deviations across folds run
  up to +/-0.15-0.2 given N=45-112 subjects. The 0.587-0.623 spread across iterations 3-5 is
  **within noise** — none of these three results should be read as confidently different from
  each other. The real signal so far is only the coarser one: none of them clearly beat the
  handcrafted-stats control (all sit at 3/7 or 4/7 tasks beaten, hovering around parity), and
  none approach a real GlucoFM comparison.
- **Iteration 6 (`baseline_v5_synthetic_finetune`) — first real improvement.** Generated 300
  synthetic subjects (`scripts/generate_synthetic_cohort.py`) via a data-calibrated
  statistical/physiological model: empirical circadian+meal-response template curves fit
  separately for diabetic (CGMacros A1c>=6.5 + all Shanghai, 126 real subjects) and
  non-diabetic (CGMacros A1c<5.7 + BIG IDEAs healthy, 23 real subjects) pools, then perturbed
  per synthetic subject with baseline offset / amplitude scaling / AR(1) residual noise / meal-
  timing jitter / missingness all drawn from the REAL calibrated variance for that class — not
  hand-picked constants (method follows Gomez et al. 2025's "calibrate simulated data to
  learned real-data properties" approach; see script docstring for full citations). 300
  subjects x 10 days = 42,067 synthetic hours, clearly tagged `dataset=synthetic_v1`
  everywhere, sanity-checked against real CGMacros stats (mean 128 vs 138 mg/dL, %time-in-
  range 80.8% vs 85.2% — plausible, not identical). Fine-tuned `baseline_v2_cleansplit`
  (5e-5 lr, 100 epochs, no VICReg) on real-clean-corpus + synthetic combined.
  - **Result: task-avg 0.623 -> 0.633, now clears the control (0.616) for the first time.**
    Per-task: diabetes 0.829->0.879, insulin-resistance 0.967->0.974, both cgmacros
    hyperlipidemia and shanghai hyperlipidemia ticked up slightly; nothing got meaningfully
    worse. Fold-to-fold variance also tightened on several tasks (diabetes std 0.138->0.087,
    IR std 0.029->0.018) — a sign of more stable representations, not just a lucky draw.
  - **Still modest, still not a GlucoFM comparison.** Best checkpoint as of this entry
    (superseding v2 on the 7-task slice) but the margin over control is small relative to
    remaining fold noise, and it's evaluated on the same 2 real cohorts (N=45/112) — not
    GlucoFM's actual 4-cohort/7-task protocol.
- **Iteration 7 (`baseline_v6_synthetic_v2_finetune`) — replication check, confirms a real but
  narrow effect.** Regenerated synthetic data with a different seed (123 vs. 42, `synthetic_v2`,
  300 subjects/42,936 hrs) and re-ran the identical fine-tune. **Result: 0.625 — smaller margin
  than v5's 0.633 but still above both control (0.616) and the no-synthetic baseline (0.623).**
  Task-by-task, the pattern is clean and mechanistically sensible:

  | Task | v2 (no synthetic) | v5 (seed 42) | v6 (seed 123) | control |
  |---|---|---|---|---|
  | Diabetes | 0.829 | 0.879 | 0.846 | 0.906 |
  | Insulin resistance | 0.967 | 0.974 | 0.974 | 0.934 |
  | Hyperlipidemia (CGMacros) | 0.539 | 0.548 | 0.542 | 0.623 |
  | Obesity (CGMacros) | 0.852 | 0.852 | 0.852 | 0.708 |
  | Hypoglycemia (Shanghai) | 0.447 | 0.440 | 0.441 | 0.493 |
  | Hyperlipidemia (Shanghai) | 0.691 | 0.698 | 0.684 | 0.546 |
  | Obesity (Shanghai) | 0.039 | 0.039 | 0.039 | 0.103 |

  **Diabetes and insulin-resistance improve consistently in both seeds; every other task is
  flat within rounding.** This makes sense: `generate_synthetic_cohort.py` only calibrates
  templates on the diabetic-vs-non-diabetic split — it has no notion of hyperlipidemia,
  obesity, or hypoglycemia status, so there's no reason those tasks should move, and they
  didn't. This is a real, mechanistically-explained, replicated effect on the 2 tasks it should
  affect — not noise. **Next natural step: extend the generator to calibrate per-task (not just
  per-diabetes-status) templates, which should extend the gain to the other tasks too** — a
  concrete, well-motivated hypothesis rather than another blind hyperparameter search.
- **Iteration 8 (`baseline_v7_synthetic_v3_finetune`) — hypothesis confirmed (0.642 on the 7-task slice, best as of this entry).**
  Measured real IR+/IR- and obese+/obese- glucose-variability ratios directly from CGMacros
  subject-level data: IR-positive subjects have **41% higher** glucose residual std than
  IR-negative; obese-positive **14% higher** than obese-negative (hyperlipidemia was not
  recalibrated — iterations 6-7 already showed zero effect there, consistent with lipids
  having no CGM-visible signature). Applied these as calibrated multipliers on synthetic
  subjects' noise/amplitude when generating `synthetic_v3` (same diabetes-template method as
  before, now also IR/obesity-aware). Fine-tuned identically to v5/v6.

  | Task | v2 (no synth) | v5 (synth, diabetes-only) | v7 (synth, +IR/obesity-aware) | control |
  |---|---|---|---|---|
  | Diabetes | 0.829 | 0.879 | **0.901** | 0.906 |
  | Insulin resistance | 0.967 | 0.974 | 0.971 | 0.934 |
  | Obesity (CGMacros) | 0.852 | 0.852 | **0.894** | 0.708 |
  | Hyperlipidemia (CGMacros) | 0.539 | 0.548 | 0.544 | 0.623 |
  | **7-task avg** | 0.623 | 0.633 | 0.642 | 0.616 |

  Diabetes now sits within 0.005 of the control ceiling — closest gap yet on that task.
  Obesity's margin over control widened from +0.144 (v5) to +0.186 (v7). Hyperlipidemia and
  hypoglycemia, exactly as predicted, stayed flat — they weren't recalibrated and there's no
  known glucose-trace mechanism for lipids specifically. **Best checkpoint as of this entry, on the 7-task / 2-cohort slice.**
  Not yet replicated with a second seed at this calibration level — that's the next check
  before scaling synthetic subject count further.
- **Iteration 10 — Hall gets real clinical labels, moves from pretrain to eval, first 3-cohort
  benchmark.** Downloaded Hall et al. 2018's actual S5 Data (SQLite, `doi.org/10.1371/journal.
  pbio.2005143.s014`): real `diagnosis` (ADA non/pre/diabetic), `glucotype` (the paper's own
  classification — literally GlucoFM's named "Hall-Glucotype" cell), and `SSPG` (gold-standard
  insulin resistance measure). Since Hall had been part of the pretraining corpus (same
  contamination issue as Shanghai originally), retrained from scratch excluding it: pretrain
  corpus now big_ideas_lab+colas_2019+azt1d+manchester only (**59,076 hrs / 266 subjects**),
  Hall joins CGMacros and Shanghai as a third fully held-out eval cohort ->
  `baseline_v9_hallheldout`. **First-ever 3-cohort, 12-task evaluation: 0.646 avg, beats
  control (0.624) — without any synthetic augmentation.** 6/12 tasks beat control (up from 3/7
  on the old 2-cohort setup). Notable: `glucotype_severe` ties control exactly at 0.990 —
  expected, since glucotype is *defined* from glucose-curve statistics in Hall's own paper, so
  it doesn't differentiate representation quality. Diabetes/IR specifically underperform
  control on the Hall cohort (0.615 vs 0.723; 0.672 vs 0.693) — cohort-dependent, not uniform.
  Fine-tuning this new base with the validated `synthetic_v3` recipe was in progress
  (`baseline_v10_hallheldout_synthetic`); iteration 11 records that result. The standing name is the section at the top of this file.
- **Iteration 11 (`baseline_v10_hallheldout_synthetic`) — an important negative result: the
  synthetic-augmentation win does NOT clearly generalize to Hall.** Fine-tuned `v9` with the
  same `synthetic_v3` recipe that improved CGMacros+Shanghai so clearly. Result: **0.642,
  slightly *below* v9's synthetic-free 0.646** on the full 12-task/3-cohort protocol. Breaking
  it down: CGMacros ticked up slightly (hyperlipidemia 0.637->0.642), Shanghai flat, but **Hall
  got worse on 2 of its 5 tasks** (insulin-resistance 0.672->0.661, hyperlipidemia
  0.587->0.522) even though Hall-diabetes improved (0.615->0.645).
  - **Honest read**: our synthetic generator's IR/obesity calibration was fit specifically on
    CGMacros' population and device characteristics (Dexcom+Libre, prediabetic/T2D adults,
    HOMA-IR-defined insulin resistance). Hall is a different population and device (Dexcom G4,
    healthier Stanford cohort, SSPG-defined insulin resistance) — the calibration doesn't
    transfer cleanly. **The earlier "clear win" (iteration 8) was real but partly an artifact
    of evaluating on only the 2 cohorts the synthetic data was calibrated toward; expanding to
    a 3rd, differently-characterized cohort changes the conclusion.**
  - **`baseline_v9_hallheldout` (no synthetic), 0.646 vs. control 0.624, was the standing checkpoint recorded at the top of this file.** It had the widest margin yet
    measured, on the closest-to-GlucoFM protocol built so far. The
    synthetic-augmentation direction isn't abandoned (it still helps the 2 cohorts it was
    calibrated on) but needs per-cohort-aware calibration, not a one-size-fits-all recipe,
    before it can be trusted to generalize.
- **Iteration 9 (`baseline_v8_synthetic_v4_finetune`) — replication of iteration 8, confirmed.**
  Third independent seed (456) with the IR/obesity-aware generator: **0.640**, essentially
  matching v7's 0.642 (obesity PR-AUC identical at 0.894 in both runs). The calibrated-generator
  effect is now solidly replicated across two independent seeds at this calibration level — no
  longer a single-run fluke. On the 7-task / 2-cohort slice, `baseline_v7_synthetic_v3_finetune` was ahead of this replication by a hair. It is not the standing checkpoint.
- **Iteration 12 (`baseline_rebaseline_20261016_mps`) — re-baseline on the corrected harness:
  0.596, beats control on 4/12.** Commit `71c5794` plus a local MPS compatibility patch (later
  committed as `f0ed624`), 2026-10-16. VICReg at the defaults (var 25, cov 1), unseeded, 150
  epochs, MPS, four real shards (3,057 subject-days / 266 subjects), best epoch 148. Control is
  now 0.635. **Not comparable with v9's 0.646**: the corrected harness drops unknown labels the
  old table counted as negatives (Shanghai hyperlipidemia N=95 not 112, Hall insulin resistance
  N=42 not 57, Hall hyperlipidemia N=56 not 57), so populations and controls changed. Every
  entry below uses this harness. R_grad (VICReg-to-JEPA gradient ratio, final encoder layer) was
  44.7319 at epoch 148: VICReg dominated the gradient. Report: `research/notes/rebaseline_report.md`.
- **Iteration 13 (`a1_vicreg_0_0`, A1 sweep winner) — VICReg off: 0.631, beats control on
  6/12.** Commit `f0ed624`, 2026-10-16. VICReg (0, 0), unseeded, 150 epochs, MPS, same four
  shards, best epoch 147, R_grad 0.0000 throughout. +0.035 vs re-baseline. Sweep also-rans, same
  commit and flags apart from the weights: (5, 0.3) 0.603, 5/12, R_grad 5.4924 -> 9.3615; (1,
  0.05) 0.597, 4/12, R_grad 1.2930 -> 1.9355. Every VICReg weight tried did worse than none.
  Reports: `research/notes/a1_a1_vicreg_0_0.md`, `a1_a1_vicreg_5_03.md`, `a1_a1_vicreg_1_005.md`.
- **Iteration 14 (`a2_normfill`) — normalize-before-fill: 0.626, beats control on 4/12.**
  Commit `d95d40a`, 2026-10-16. Missing slots go to 0.0 in normalized space instead of -3.0.
  VICReg (0, 0), unseeded, 150 epochs, MPS, best epoch 147. -0.005 vs A1, within noise; kept in
  the code as the base for A3. Report: `research/notes/a2_normfill.md`.
- **Iteration 15 (`a3_masktoken`) — mask token keeps hour/stream identity: 0.677, beats control
  on 9/12.** Commit `84a4bfb`, 2026-10-16. Fully-missing patches now get `mask_token` plus hour
  and stream embeddings instead of a bare `mask_token`. VICReg (0, 0), unseeded, 150 epochs, MPS,
  best epoch 148. +0.051 vs A2. Report: `research/notes/a3_masktoken.md`.
- **Iteration 16 (`a3_masktoken_rep1`) — A3 replication: 0.681, beats control on 10/12.** Same
  commit `84a4bfb` and flags, second unseeded run, 2026-10-16, best epoch 147. +0.004 vs the
  first A3 run, +0.055 vs A2. **A3 confirmed: two-run mean 0.679.** Single tasks still swing
  (Shanghai hypoglycemia 0.589 vs 0.505 between the two runs). Report:
  `research/notes/a3_masktoken_rep1.md`.
- **Iteration 17 (`b3_blockmask_s42`) — contiguous block masking: 0.651, beats control on
  7/12.** Commit `8c37b49`, 2026-10-16. Three non-overlapping 4-hour blocks, randomly rotated on
  the 24-hour cycle, synchronized across streams, fixed 24/48 tokens masked (previously a random
  24-29). VICReg (0, 0), seed 42, 150 epochs, MPS, best epoch 145. -0.028 vs A3 confirmed;
  single seed, not adopted. Report: `research/notes/b3_blockmask_s42.md`.
- **Iteration 18 (`synth_v2_s42`) — clean synthetic augmentation: 0.669, beats control on
  9/12.** Commits `efde5df` (generator) and `e35bb71` (leakage guard), 2026-10-16. A3 model code
  plus four real shards plus 3,000 synthetic subject-days generated only from pretrain cohorts
  (T1D diabetic pool, no T2D patterns), provenance embedded in the shard and checked by the
  guard. VICReg (0, 0), seed 42, 150 epochs, MPS. -0.010 vs A3 confirmed. Training loss bottomed
  at epoch 71 and then rose, so `best.pt` is epoch 71, unlike the end-of-training checkpoints
  above. **Name collision:** this `synthetic_v2` is a new, pretrain-only shard, not the
  eval-derived seed-123 `synthetic_v2` of iteration 7. Report: `research/notes/synth_v2_s42.md`.
- **Eval-only probes on the two A3 checkpoints (no retraining, not separate iterations):**
  - **A4, observed-only pooling in `encode()` (commit `dadd096`): rejected.** 0.631 and 0.629
    vs 0.677 and 0.681 (-0.046, -0.052), 5/12 on both. Likely because where data is missing
    carries signal the probe uses; not tested directly. Reports:
    `research/notes/a4_pool_a3ckpt.md`, `a4_pool_a3rep1ckpt.md`.
  - **B2, separate state/event pooling, 256-D (commit `a1cc30a`): inconclusive; the 128-D mean
    stays.** 0.650 and 0.670 (-0.027, -0.011), 6/12 and 8/12. Doubling the probe input on
    42-112 subjects may cause overfitting, so the drop is not a clean verdict on pooling. Reports:
    `research/notes/b2_concat_a3ckpt.md`, `b2_concat_a3rep1ckpt.md`.
- **Iteration 19 (`sixshard_s42`) — expanded real corpus: 0.669, beats control on 9/12.** Code
  `ba52927` (A3 model code), new shards built by `c4d89b1` on `exp/new-datasets`, 2026-10-16. The
  four A3 shards plus BrisT1D-Open (3,656 subject-days, 20 T1D subjects) and HUPA-UCM (1,885
  subject-days, 23 T1D subjects): 8,598 subject-days / 309 subjects, no synthetic shard. Both new
  cohorts are T1D-only. VICReg (0, 0), seed 42, 150 epochs, MPS. -0.010 vs A3 confirmed. Task
  split: diabetes and insulin-resistance tasks gain (Hall diabetes 0.757, the highest yet and above
  control; Hall insulin resistance 0.793; CGMacros diabetes 0.844, still below control), offset by
  hyperlipidemia drops (CGMacros 0.630, Hall 0.395, below control). Training loss bottomed at
  epoch 57 and then rose, as in iteration 18, so `best.pt` is epoch 57. Report:
  `research/notes/sixshard_s42.md`.
- **Iteration 20 (`a3_masktoken_s42`) — plain A3 with seed 42 (seed control): 0.659, beats
  control on 7/12.** Code `ba52927`, model code identical to A3 (`84a4bfb`), 2026-10-16. Same four
  shards and flags as A3 plus `--seed 42`; best epoch 149. -0.020 vs A3 confirmed. Both
  hyperlipidemia tasks drop below control (CGMacros 0.593 vs control 0.623; Hall 0.462 vs control
  0.479). The CGMacros hyperlipidemia drop seen in iterations 17-19 therefore appears without any
  code or data change: it is run-to-run variance, not evidence against those changes. On Hall
  hyperlipidemia, B3 (0.379) and six-shard (0.395) still sit about 0.07-0.08 below this run;
  that gap is unresolved with one run each. Report: `research/notes/a3_masktoken_s42.md`.
- **Seed variance (from iteration 20).** A3 now spans 0.659-0.681 over three runs (two unseeded,
  one seed 42): a spread of 0.022, not the 0.004 the two unseeded runs suggested. That is as large
  as or larger than the same-seed deltas of iterations 17-19, so none of those is resolved by a
  single run. Against A3 seed 42 (0.659): B3 (iteration 17) -0.008, synthetic (iteration 18)
  +0.010, six-shard (iteration 19) +0.010. B3 is still not adopted; synthetic and six-shard are
  neutral. Seed 42 is one random draw, not a "bad seed": this measures run-to-run variance.
  Future comparisons need several seeds per arm, or a same-seed design reported with that spread.
