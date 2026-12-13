# Per-subject clearance rate (pooled Deconv-SysID) as a 13th v3 feature

Date: 2026-10-19. Readout-only: frozen `a3_masktoken_{s42,s0,s1}`, no training, `src/cgmfm/model.py` untouched. Nothing committed.
Script: `scripts/diag_subject_clearance.py` (new, untracked). Outputs: `models/eval/per_subject_clearance/` (`results_long.csv`, `diagnostics.json`, `subject_clearance.csv`).

## Verdict

**Null.** Pooling across days fixes the reliability problem: subject-level split-half reliability is **0.77–0.84**, against 0.45–0.82 for the old per-day mean. But the resulting clearance rate carries **no insulin-resistance signal**, and adding it to v3 costs about as much as a column of pure noise.

| Question | Answer |
|---|---|
| v3 + `k_disp_subject` beats v3 (0.7352)? | **No.** 0.7262 (Δ **−0.0090**, 5/30 pairs > 0). Noise columns: Δ −0.008 / −0.011 / −0.014. |
| Correlates with IR better than per-day? | **No.** r = **+0.01** (cgm IR), **−0.09** (hall IR). Per-day `kappa_brake`: −0.57 / −0.40. Per-day `k_disp`: −0.19 / −0.05. |

## Method

For each eval subject, all days are pooled:
1. Pre-processing is reused verbatim from `diag_deconv_fractal.py`. Gaps of ≤2 slots are bridged linearly, which handles Shanghai's 15-min cadence. Smoothing is mask-aware Gaussian with σ = 10 min. Central differences give ġ (mg/dL/min) and g̈.
2. Keep points with smoothed **g > 70**, **ġ < 0** and **g̈ ≥ 0** (convex autonomous decay).
3. log g = −k t + c gives the pointwise k = −ġ/g. Three estimators, one value per subject (h⁻¹):
   - **`k_subj_med`** (primary, decided before seeing results): median of pooled −ġ/g.
   - `k_subj_huber`: Huber regression −ġ = k·g, no intercept.
   - `k_subj_basal` (sensitivity check): median of −ġ/(g − basal) over g − basal > 10, with basal = the subject's 10th percentile across all days. This is the "better baseline" suggested in `deconv_fractal_test.md`.
4. The value goes straight into the probe as column 13 after the v3 12-D (subject mean of `encode()`), with no day averaging.
   - Fallback to the pretrain-subject median when a subject has fewer than 6 pooled points. **No eval subject needed it:** median 471–828 points per subject over 8–13 days.

Protocol is identical to `deconv_fractal_test.md`:
- 3 checkpoints × probe seeds 0–9 = 30 pairs, harness `probe_task` on cgmacros, shanghai_split and hall (12 tasks).
- The same 3 pure-noise controls (same RNG seeds).
- **The v3 baseline reproduces exactly: 0.7352** (s42 0.7341, s0 0.7374, s1 0.7341).

## Results (3 ckpt × probe seeds 0–9)

| Variant | s42 | s0 | s1 | **3-ckpt 12-task** | **Δ vs v3** | +/− of 30 | 11-task (no sh_ob) |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 | 0.7341 | 0.7374 | 0.7341 | **0.7352** | — | — | 0.7541 |
| **+k_subj_med** (primary) | 0.7240 | 0.7278 | 0.7267 | 0.7262 | **−0.0090** | 5 / 25 | 0.7533 |
| +k_subj_huber | 0.7257 | 0.7285 | 0.7274 | 0.7272 | −0.0080 | 6 / 24 | 0.7491 |
| +k_subj_basal | 0.7203 | 0.7230 | 0.7271 | 0.7235 | −0.0117 | 3 / 27 | 0.7432 |
| +noise0 | 0.7254 | 0.7223 | 0.7353 | 0.7277 | −0.0076 | 10 / 20 | 0.7401 |
| +noise1 | 0.7186 | 0.7323 | 0.7225 | 0.7245 | −0.0107 | 6 / 24 | 0.7445 |
| +noise2 | 0.7157 | 0.7194 | 0.7277 | 0.7209 | −0.0143 | 2 / 28 | 0.7449 |
| *ref: per-day +k_disp* | | | | *0.7296* | *−0.0056* | | |
| *ref: per-day +kappa_brake* | | | | *0.7350* | *−0.0003* | | |

All three pooled estimators fall inside the noise band (−0.008 to −0.014). On the 11 well-powered tasks `k_subj_med` is −0.0008, essentially zero. Most of its 12-task loss is the 4-positive `shanghai_split/obesity` (−0.099).

Per-task Δ vs v3 (3-ckpt mean):

| Cohort / task | v3 | +k_subj_med | +k_subj_huber | +k_subj_basal | noise (mean of 3) |
|---|---:|---:|---:|---:|---:|
| cgm / diabetes | 0.805 | −0.010 | +0.001 | +0.026 | −0.012 |
| cgm / insulin_resistance | 0.964 | −0.005 | −0.003 | −0.008 | −0.006 |
| cgm / hyperlipidemia | 0.675 | −0.021 | −0.018 | −0.024 | +0.001 |
| cgm / obesity | 0.851 | −0.007 | −0.012 | −0.021 | −0.016 |
| sh / hypoglycemia | 0.732 | −0.004 | −0.018 | −0.026 | −0.013 |
| sh / hyperlipidemia | 0.745 | +0.016 | +0.000 | −0.008 | −0.012 |
| sh / obesity (4+) | 0.527 | −0.099 | −0.041 | −0.020 | −0.010 |
| hall / diabetes | 0.731 | +0.012 | +0.001 | +0.000 | −0.005 |
| hall / glucotype_severe | 0.991 | −0.005 | −0.002 | −0.000 | −0.003 |
| hall / insulin_resistance | 0.788 | **−0.015** | −0.012 | −0.023 | −0.009 |
| hall / hyperlipidemia | 0.491 | +0.000 | +0.003 | −0.014 | −0.002 |
| hall / obesity | 0.523 | **+0.028** | +0.004 | −0.024 | −0.042 |

**Both IR tasks get worse** (cgm −0.005, hall −0.015), which is the opposite of the hypothesis. The only gain clearly above noise is `hall/obesity` (+0.028, about +0.07 relative to noise). That repeats the per-day `k_disp` result on the same task (+0.033) and again does not transfer to `cgm/obesity` (−0.007). It is a single task and was not pre-registered, so treat it as a hypothesis only.

## IR association

Point-biserial r with the binary task label, s42 frames, the same computation as `deconv_fractal_test.md`. Spearman ρ with the continuous measure: SSPG for hall, HOMA-IR = FPG·insulin/405 for cgmacros.

| Feature | cgm IR (r) | hall IR (r) | cgm HOMA-IR (ρ, n=45) | hall SSPG (ρ, n=42) |
|---|---:|---:|---:|---:|
| per-day `kappa_brake` (ref) | **−0.569** | **−0.404** | — | — |
| per-day `k_disp` (ref) | −0.185 | −0.049 | — | — |
| **pooled `k_subj_med`** | **+0.010** | **−0.094** | +0.035 | −0.040 |
| pooled `k_subj_huber` | −0.012 | −0.086 | +0.044 | −0.004 |
| pooled `k_subj_basal` | +0.062 | +0.069 | −0.078 | +0.148 |

All |r| ≤ 0.15. With n ≈ 42–45 none is distinguishable from zero (|r| > 0.30 would be needed for p < 0.05). Pooling made the estimate *more* reliable but *less* IR-associated than even the per-day version on CGMacros.

## Diagnostics

| | cgmacros | shanghai_split | hall |
|---|---:|---:|---:|
| Split-half reliability (odd vs even days, Spearman-Brown), **pooled `k_subj_med`** | **0.77** | **0.84** | **0.82** |
| Split-half reliability, old method (mean of per-day `k_disp`) | 0.54 | 0.82 | 0.45 |
| Median pooled points / days per subject | 828 / 12 | 802 / 13 | 471 / 8 |
| `k_subj_med` median (IQR), h⁻¹ | 0.115 (0.103–0.136) | 0.122 (0.100–0.153) | 0.114 (0.101–0.141) |

- Redundancy with v3: R² of `k_subj_med` from the 12-D is **0.48**. Its strongest functional correlate is `std` (r = +0.36). It is mostly orthogonal to v3, but that orthogonal part does not predict the labels.
- Pretrain prior (used for fallback only, and never triggered): `k_subj_med` 0.094, `k_subj_huber` 0.104, `k_subj_basal` 0.571 h⁻¹.

## Why it fails

1. **The specified estimator measures the wrong decay.** With g > 70 *absolute*, −ġ/g assumes decay toward 0 mg/dL. The median of 0.115 h⁻¹ implies a half-life of about 6 h, which is not physiological. The quantity is mostly "descent speed ÷ level", which is why its strongest correlate is `std`. The basal-referenced version (0.50–0.54 h⁻¹, t½ ≈ 1.3 h) is physiologically plausible, but it is just as null (r ≤ 0.15) and the worst in the probe.
2. **Reliable ≠ informative.** Pooling fixed the noise (split-half 0.45–0.54 → 0.77–0.82 in cgm and hall), so the earlier "too noisy per day" explanation was only part of the story. A stable per-subject trait remains, and it is unrelated to IR.
3. **The convex-decay filter keeps the wrong segments.** Free-living decay points with g̈ ≥ 0 are dominated by the tails of overlapping meal responses and the slow nocturnal drift. None of those is an insulin-driven clearance phase you could identify without knowing the input. The IR-relevant dynamics measured so far (`kappa_brake`, the braking of the *rise*) sit on the rising limb, and v3's `acf_30m` / `acf_int_3h` already capture them (R² 0.91).
4. **Any 13th column must beat about +0.011 to break even** at n ≈ 40–57 with StandardScaler + LogReg(C=1). A near-zero-signal feature lands exactly where this one does.

## Caveats

- No input deconvolution was done (meal times are unknown in Hall and Shanghai). This is the "pooled autonomous decay" shortcut, not a fit of a shared kernel hₛ to inputs. A true Deconv-SysID would need meal logs. CGMacros has them, so that is the one cohort where it could be tested.
- Only one functional form (mono-exponential), and thresholds were taken as specified (70 mg/dL, g̈ ≥ 0, ≥6 points), not tuned.
- Correlations are univariate and use s42 frames. `k_subj_*` does not depend on the checkpoint; only the subject alignment does.
