# Architecture diagnosis and next-step plan

- Date: 2026-10-16
- Code read: `exp/synth-augment` at `db38c4c` (A3 model code, identical to `84a4bfb` in `src/cgmfm/model.py`). All file:line citations refer to that tree.
- Inputs: the two external analyses' claims (as summarized in the brief), the run reports in `research/notes/`, the training logs in `logs/`, and the raw eval reports in `models/checkpoints/*/raw_eval_report.md`.
- No code changes, no training. The only new numbers here come from re-reading existing logs and reports (section 1.6 and 1.9).

Two corrections to the brief's framing before starting:

- **The CGMacros diabetes gap is larger for the champion than 0.844 vs 0.906.** 0.844 is `sixshard_s42`. The three A3 runs score 0.776, 0.818 and 0.758 (mean 0.784) against the 0.906 control.
- **"±0.022" is a range, not a ± band.** The three A3 runs span 0.659-0.681 (range 0.022, roughly ±0.011 around their 0.672 mean).

## 1. Verified facts

### 1.1 Probe

- **Type: L2-regularized logistic regression on standardized features.** `scripts/eval_harness.py:186-189`: `StandardScaler` fit on the training fold, then `LogisticRegression(max_iter=2000, class_weight="balanced")`. Everything else is sklearn's default: L2 penalty, `C=1.0`, lbfgs. C is never tuned.
- **CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`, `scripts/eval_harness.py:183`; k drops when a class has fewer than 5 members (`:181-182`, Shanghai obesity uses k=4). The fold seed is the `--seed` flag (`:420-421`), fixed at 0 in every run so far, so all runs share the same splits.
- **Metric:** average precision per fold, averaged over folds (`:190-192`); the headline is the unweighted mean over the 12 tasks (`:450`).
- **Input dim: 128** for the embedding (`model.py:31`, `encode()` at `model.py:241-247`), **6** for the control (`eval_harness.py:174-175`).
- **Per-task N** (from the A3 reports): CGMacros 45 on all four tasks; Shanghai hypoglycemia 112, hyperlipidemia 95, obesity 112 (4 positives); Hall diabetes 57, glucotype_severe 57, insulin_resistance 42, hyperlipidemia 56, obesity 57 (8 positives). Training folds hold 4/5 of that: 34-36 subjects on CGMacros and Hall insulin resistance, 76-90 on Shanghai.
- **Is p >> N? Yes, on every task.** p = 128 exceeds the training-fold N on all 12 tasks, by 3.5x on CGMacros. The control has p = 6. The two arms therefore run the same probe at very different p/N ratios, with a fixed C=1 that is weak regularization for 128 standardized features on 36 subjects.

### 1.2 Input normalization

- **Global constant affine, not per-day z-score.** `src/cgmfm/data.py:94` (training) and `scripts/eval_harness.py:135` (eval): `np.where(mask, (values - 120.0) / 40.0, 0.0)`. Same constants for every day, subject and cohort; unobserved slots are set to 0.0 (i.e. 120 mg/dL) and flagged by the mask.
- Grid values are raw mg/dL averaged per 5-min slot with no interpolation (`data.py:40-65`, comment at `data.py:8-10`).
- **Absolute level is therefore present at the input.** Where level could be compressed is inside the model (section 2, C).

### 1.3 Control baseline

- `scripts/eval_harness.py:156-177`. Per subject, all observed readings across all days are concatenated (`:165-172`), then six statistics: mean, SD, CV, fraction <70, fraction 70-180, fraction >180 mg/dL (`:173-175`).
- It goes through the same `probe_task` as the embedding (`:395-396`), with p = 6.
- No MAGE, no LBGI/HBGI, no time-of-day features.

### 1.4 Pooling

- **Yes: a plain mean over all 48 tokens (24 hours x 2 streams).** `src/cgmfm/model.py:245-247`: `tokens = target_encoder.embed_tokens(...)`, `ctx = target_encoder.encoder(tokens)`, `return ctx.mean(dim=1)`.
- The tokens are contextualized by 3 self-attention layers before pooling, so the mean is not a pure bag of hours; hour-of-day enters as an added embedding (`model.py:99-103`).
- Mask tokens (fully missing hours) carry hour and stream identity since A3 (`model.py:105-106`) and are included in the mean. A4 (observed-only mean) cost about 0.05 (Iteration log, A4 note).

### 1.5 Backbone

- `DualStreamEncoder` (`model.py:69-114`). The day is decomposed into a **state** stream, a mask-aware 2-hour moving average (`model.py:40-48`, `window=24` steps), and an **event** stream, the residual `(values - state) * mask` (`model.py:51-55`).
- Each stream is cut into 24 hourly patches of 12 samples (`model.py:58-61`), each patch linearly projected to 128-D (`state_proj`, `event_proj`, `model.py:78-79`), and hour-of-day plus stream-type embeddings are added (`model.py:102-103`). That gives 48 tokens.
- Encoder: `nn.TransformerEncoder` of 3 `nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, gelu)` (`model.py:85-89`). `norm_first` is left at PyTorch's default `False`, so it is **post-LayerNorm**: every token leaving each layer is LayerNorm-ed across its 128 dims. There is no final extra norm.
- Predictor: 1-layer transformer with learned query tokens and its own position embedding (`model.py:117-141`). TD heads: 2-layer MLPs predicting hour h+1's target latent from hour h's online latent, per stream (`model.py:144-156`, loss at `:224-228`).
- 625,536 trainable parameters (run headers).

### 1.6 EMA and steps

- **tau = 0.997.** Default `--ema-momentum 0.997` (`scripts/pretrain_baseline.py:103`), constant `EMA_MOMENTUM` (`model.py:36`), applied every optimizer step (`pretrain_baseline.py:192`, update rule `model.py:181-184`). No tau schedule.
- **Steps per epoch on 3,057 subject-days at batch 128: 23** (`drop_last=True`, `pretrain_baseline.py:74-75`), so **3,450 steps** over 150 epochs. The EMA time constant is 1/(1-0.997) ≈ 333 steps, about 14.5 epochs here.
- **There is no learning-rate schedule** (no scheduler in `pretrain_baseline.py`); lr is constant at 1e-4.
- **Checkpoint selection is by lowest epoch-average training loss** (`pretrain_baseline.py:220-223`).

New from existing logs: **every run reaches its loss minimum at about 3,400-3,900 optimizer steps, whatever the corpus size.**

| Run | Subject-days | Steps/epoch | Min-loss epoch | Step at minimum | Loss at min | Loss at epoch 149 | Total steps |
|---|---|---|---|---|---|---|---|
| a3_masktoken | 3,057 | 23 | 148 | 3,427 | 0.0403 | 0.0405 | 3,450 |
| a3_masktoken_rep1 | 3,057 | 23 | 147 | 3,404 | 0.0435 | 0.0439 | 3,450 |
| a3_masktoken_s42 | 3,057 | 23 | 149 | 3,450 | 0.0366 | 0.0366 | 3,450 |
| b3_blockmask_s42 | 3,057 | 23 | 145 | 3,358 | 0.0425 | 0.0425 | 3,450 |
| synth_v2_s42 | 6,057 | 47 | 71 | 3,384 | 0.0393 | 0.0601 | 7,050 |
| sixshard_s42 | 8,598 | 67 | 57 | 3,886 | 0.0390 | 0.0742 | 10,050 |

The four-shard runs simply stop at 3,450 steps, right at the turning point. (This also corrects the earlier synth/six-shard reports: in optimizer steps, their best checkpoints are matched to A3's, not "mid-training versus end of training".)

### 1.7 Masking

- **Scattered uniform random over all 48 tokens, independently per stream.** `model.py:186-193`: one ratio per batch drawn from `MASK_RATIO_RANGE = (0.5, 0.6)` (`model.py:37`), `n_mask = round(48 * ratio)` (24-29 tokens), then a random permutation per row.
- State and event tokens of the same hour are masked independently, and adjacent hours are masked independently.
- Context encoder sees only kept tokens (`model.py:200-202`); MCR targets are EMA-target-encoder latents at masked positions (`model.py:206-211`).
- (B3's block masking lived only on `exp/b3-blockmask`; it is not in this tree.)

### 1.8 Day-to-subject aggregation

- **Embedding: unweighted mean of day embeddings.** `scripts/eval_harness.py:145-152` sums `encode()` outputs per subject and divides by the number of days. Every day weighs the same regardless of how many readings it has.
- **Control: statistics over all pooled readings** (`:171-175`), so days weigh by their number of observed readings.
- Probing is one row per subject; no day-level probing.

### 1.9 Probe fold noise (from existing reports)

Per-task fold standard deviations on the three A3 checkpoints run 0.000-0.206 (median 0.083-0.105). Treating the five folds as independent, the standard error of the 12-task mean from fold noise alone is about **0.014-0.016 per run**. Caveat: the folds are the same for every run (seed 0), so part of this is common-mode and cancels in run-to-run differences; how much is not measured yet (plan item 0a).

## 2. Mechanism assessments

**A. Probe estimation variance as the dominant noise source. Strongly plausible; partly testable today.** The probe fits 128 standardized features on 34-90 training subjects with a fixed, untuned C=1 (`eval_harness.py:186-189`), while the control fits 6 features with the same probe. Fold-level SDs of 0.08-0.10 imply about ±0.015 on the 12-task mean from fold noise alone (1.9), comparable to the 0.022 range across A3 runs. What is not yet known is how much of that range is the probe (split assignment, C) versus pretraining randomness, because every run used probe seed 0. Two features make this the first thing to resolve. Shanghai obesity has 4 positives and k=4, so one subject moves its AP a lot. And p > N on every task, so a stronger, tuned penalty (or a low-dimensional projection) could change both the means and the variance. If the probe dominates, every A-vs-B comparison so far is underpowered at one run per arm.

**B. 24-hour mean pooling washing out slow metabolic signals. Possible but weakly supported by what we have.** The pooled vector is a plain mean of 48 contextualized tokens (`model.py:245-247`), so any hour-specific pattern survives only as far as the 3 attention layers write it into every token. Dawn-phenomenon and postprandial-tail information would have to be spread across the day's tokens to survive. Against B as the main bottleneck: the two pooling variants we tried did not help. B2 (separate state/event means) was neutral to negative, and A4 (dropping mask tokens) was clearly worse. The more specific evidence (circadian windows) is untested. A test must hold the probe fixed: circadian pooling multiplies p by 4 or more, which on 36 subjects is a probe change as much as a pooling change.

**C. Absolute level/burden signal loss. The leading explanation for the diabetes gap, but it is a probe-extraction question, not a normalization one.** The input keeps absolute level: normalization is a fixed global affine (`data.py:94`, `eval_harness.py:135`), not per-day. Level then flows only through the state stream (`model.py:53`); the event stream removes it by construction (`model.py:54`). Two places can compress it:
- **Post-LayerNorm tokens** (`model.py:85-89`, default `norm_first=False`) keep level only as a direction in 128-D, not a magnitude.
- **The objective**: MCR targets are latents, not raw values (`model.py:206-211`). Level is needed only to the extent it helps predict a masked token's latent. Because the state stream is a 2-hour moving average, neighboring visible state tokens already carry most of it.

The label side makes level decisive. CGMacros diabetes is HbA1c ≥ 6.5 (`eval_harness.py:73`), and HbA1c tracks mean glucose almost linearly (the ADAG relation puts HbA1c 6.5% near a mean of about 140 mg/dL). The control hands the probe the mean and the time above 180 mg/dL as single features (`:173-175`). The embedding must recover the same quantity as a direction among 128 standardized dimensions from 36 training subjects. So the gap is consistent with level being present but costly to extract, as much as with level being lost. Proposal 1 below separates the two.

**D. EMA target lag on large corpora explaining the mid-training loss rise. Not supported in that form.** tau is fixed per step (`pretrain_baseline.py:103`, applied each step at `:192`), so the target's lag is the same ~333 steps on every corpus. In epochs, a larger corpus means less lag per epoch, not more. The table in 1.6 shows the turn is tied to optimizer step count (about 3,400-3,900 steps) on every corpus. The four-shard runs never passed that point because 150 epochs is 3,450 steps for them. After the turn, both MCR and TD rise together. The logged VICReg variance term (weight 0, logged only) falls from 0.854 to 0.767 on six-shard and from 0.888 to 0.829 on synth_v2. That means pooled online representations spread out while the loss rises. That pattern fits targets becoming more varied (harder to predict) with constant lr and no schedule, not overfitting: this is training loss, and nothing is held out. Whether the later representations probe better or worse is unknown: no `last.pt` has been evaluated. Checkpoint selection by training loss (`pretrain_baseline.py:220-223`) may be choosing on the wrong criterion.

**E. Scattered-mask interpolation shortcut. Plausible mechanically; one experiment so far, inconclusive.** Masking is uniform over 48 tokens with independent streams (`model.py:186-193`), so for a masked state token the neighbors at h-1 and h+1 are usually visible. The state stream is a 2-hour moving average (`model.py:40-48`), so neighboring state patches overlap heavily in raw data. The same hour's event token is visible about half the time, and state + event reconstructs the hour's raw values. That makes local interpolation a cheap path to low MCR loss. The one test, B3 (3 contiguous, synchronized 4-hour blocks), was -0.008 against the same-seed A3 control: within the 0.022 range, so neither confirmed nor refuted. Even block masking leaks through the 2-hour moving average at block edges. A clean test needs several seeds per arm, and probably a state stream that does not cross patch boundaries inside masked blocks.

## 3. Plan, ordered by cost

Conventions for every item: evaluate on the three existing A3 checkpoints (`a3_masktoken`, `a3_masktoken_rep1`, `a3_masktoken_s42`) unless stated. Report paired differences per checkpoint, and repeat the probe over probe seeds 0-9 once 0a has measured probe noise. "Eval" cost: one harness run, a few minutes on MPS (all evals in this session finished within minutes). Training cost: about 8-12 minutes for a four-shard 150-epoch run, about 25 minutes for six-shard (observed).

### Tier 0: no pretraining, no model change

**0a. Probe noise floor (tests A). No code change: the harness already has `--seed` (`eval_harness.py:420-421`).**
- Do: re-evaluate the three A3 checkpoints with probe seeds 0-9 (30 evals).
- Report: per-checkpoint SD of the 12-task mean across probe seeds, and the per-task SD.
- Falsification: if the probe-seed SD of the 12-task mean is ≤ 0.005, split noise is not the dominant term in the 0.022 range, and pretraining variance is. If it is ≥ 0.01, the probe is a first-order noise source and every comparison needs repeated CV.
- Cost: about 30 evals, roughly 1-2 hours of MPS time, unattended.

**0b. Late checkpoints (tests D and checkpoint selection). No code change.**
- Do: evaluate `last.pt` (epoch 149, about 7,050 and 10,050 steps) for `synth_v2_s42` and `sixshard_s42`, against their `best.pt` (about 3,400-3,900 steps).
- Falsification: if `last.pt` ≥ `best.pt` by more than probe noise, the loss rise is not degradation, and training-loss checkpoint selection is suppressing the larger-corpus runs. If `last.pt` is clearly worse, the turn marks real degradation.
- Cost: 2 evals.

**0c. Proposal 1: recoverability of summary statistics, plus a 3-way diabetes probe (tests C versus A).**
- *Recoverability.* From the frozen 128-D embedding, regress mean, SD, CV, %TIR (70-180), %TAR (>180), %TBR (<70) and MAGE with ridge regression (nested CV for alpha). Report CV R². Run it at two levels:
  - **Day level:** thousands of days from the pretraining shards and eval shards. Well powered; this is the real test of whether level survives `encode()`.
  - **Subject level:** the eval cohorts. Matches the probe.
- *3-way probe on CGMacros diabetes, also run on Hall diabetes:* (i) embedding alone, (ii) the six control statistics alone, (iii) concatenation. Same probe, repeated CV over 10 probe seeds, and add a tuned-C variant so p/N is not confounded.
- Falsification of C (level lost):
  - **C supported:** day-level R² for mean glucose is low (say < 0.7).
  - **C rejected, extraction is the problem (points to A):** R² is high (≥ 0.9), yet the embedding probe still trails the stats probe.
- Also read off: if concatenation beats stats alone beyond noise, the embedding adds information the control lacks. That is the project's core claim, and it would be directly reportable.
- Needs: a small new diagnostic script (MAGE has no implementation in the repo today), not a model change.
- Cost: a few minutes of compute after the script exists.

**0d. Probe capacity sweep (tests A on the mean, not just the variance).**
- Do: on the same frozen embeddings, sweep logistic C over {0.001, 0.01, 0.1, 1}, PCA-k over {4, 8, 16, 32} before the probe, and ridge classification. Use nested CV so the choice is made inside training folds only.
- Falsification: if the best nested-CV setting changes the 12-task mean by less than the 0a noise floor, probe capacity is not limiting. If it moves the mean by more than about 0.02 (or closes most of the CGMacros diabetes gap), the probe is the bottleneck, and every result so far understates the embedding.
- Cost: minutes.

**0e. Embedding health check.**
- Do: compute the effective rank and per-dimension SD of subject embeddings per cohort.
- Why: the logged VICReg variance term near 0.88 at A3's end means pooled per-dimension SD around 0.12. Standardizing low-variance dimensions in the probe (`eval_harness.py:186`) can amplify noise. This explains 0d's results rather than testing a mechanism.
- Cost: minutes.

### Tier 1: no pretraining, new readout

**1a. Proposal 2: circadian-window pooling plus moments, PCA-ridge probe (tests B).**
- Readout: four 6-hour windows (hours 0-5, 6-11, 12-17, 18-23), mean pooled per window over both streams. Optionally add per-window SD of tokens. That is 512-1,024 dimensions before reduction.
- **Must be run as a 2x2:** {48-token mean, circadian windows} x {current probe, PCA + tuned ridge/logistic}. Otherwise any gain is unattributable: going from 128 to 512+ dimensions on 36 subjects is a probe change in its own right. B2's 256-D result already showed probe dimensionality alone can move scores by 0.01-0.03.
- Falsification of B: under the same reduced probe, circadian pooling ≤ mean pooling + the 0a noise floor, on all three checkpoints.
- Needs: an `encode()` or harness variant. It is cheap, but it is a code change for review.
- Cost: a few evals per checkpoint.

### Tier 2: retraining, multi-seed only

Every retraining comparison from here on: at least 3 seeds per arm, the same seeds across arms (paired), reporting the paired delta with its spread. That is about 30-40 minutes per four-shard arm and about 75 minutes per six-shard arm.

- **2a. Longer four-shard training (tests D's consequence).** Train A3 for 300 epochs (6,900 steps) with 3 seeds, evaluating `best.pt` and checkpoints every 50 epochs. Only worth doing if 0b shows late checkpoints are not worse. Falsification: if the four-shard runs also turn at about 3,400-3,900 steps and later checkpoints probe no better, the turn is a training-dynamics artifact to fix (lr schedule, tau schedule), not extra capacity to use.
- **2b. Level-preserving objective (tests C causally). Only if 0c shows level is weak in the embedding.** Add an auxiliary target, for example predicting each masked patch's raw mean glucose, or keep a level channel outside LayerNorm. Compare with A3 at matched seeds. Falsification: CGMacros and Hall diabetes do not move beyond the paired spread.
- **2c. Leakage-aware masking (tests E). Only after the probe noise floor is known.** Redo block masking with synchronized streams and a state stream computed within patches, so the 2-hour average does not cross masked block edges. 3 seeds against A3 at the same seeds. Falsification: paired delta within spread.

### Not recommended yet

Further corpus expansion or synthetic augmentation. Both measured +0.010 against the same-seed control, inside the run-to-run range, and the step-count analysis means larger corpora were stopped at the same effective training length as A3.

## 4. Single highest-EV recommendation

**Run Proposal 1 (0c), with probe seeds 0-9 and a tuned-C arm, on the three existing A3 checkpoints.**

1. It costs no pretraining: one small diagnostic script and minutes of compute.
2. It is the only item that separates the two live explanations for the largest, most clinically meaningful gap (CGMacros diabetes, 0.784 for A3 versus the 0.906 control): level is missing from the embedding (C), or level is present and the 128-D probe on 36 subjects can't extract it (A). Those lead to opposite next steps, a new objective versus a new readout, so knowing which one holds decides what Tier 2 should be.
3. Its concatenation arm produces a directly reportable result either way: whether the embedding adds anything beyond the clinician's summary statistics.
4. The repeated probe seeds produce the noise floor that every later comparison needs anyway, folding most of 0a into the same run.
