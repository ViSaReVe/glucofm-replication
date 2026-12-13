# Step 1 Readout Test: Deconv-SysID + Fractal-Flow Operators on Top of `A3-TopK v3`

Date: 2026-10-19. Spec: [innovation_directions.md](research/notes/innovation_directions.md) (Directions 1 and 2).
Script (standalone, `model.py` **unchanged**): [diag_deconv_fractal.py](scripts/diag_deconv_fractal.py), summariser [summarize_deconv_fractal.py](scripts/summarize_deconv_fractal.py).
Artifacts: `models/eval/deconv_fractal/{results_long.csv, summary.csv, diagnostics.json, *_table.md}`, log `logs/diag_deconv_fractal.log`.

---

## 0. Verdict (TL;DR)

**Negative result. None of the 13 operators, and none of the 4 combinations, improves on `v3` (`0.7352`).**

- Best single additions are **neutral**: `+kappa_brake` `0.7350` (Δ `−0.0003`, 13/30 pairs positive) and `+noc_floor` `0.7342` (Δ `−0.0010`).
- Every other operator scores **−0.006 to −0.028**, and the combinations lose more the more they add: `+FractalCompact(3)` −0.024, `+Fractal(6)` −0.036, `+Deconv(5)` −0.050, `+All(11)` **−0.063** (0/30 pairs positive).
- **Noise control:** adding one column of pure Gaussian noise costs **−0.008 to −0.014** (mean −0.011). With ~40–57 subjects per task, any 13th feature has to be worth about +0.011 just to break even. `kappa_brake` and `noc_floor` clear the noise floor (they carry real signal) but add nothing beyond `v3`. `tail_2h_1h` (−0.022) and `dawn_slope` (−0.028) do **worse than noise**: they pick up fold-specific spurious associations.
- **Why it failed (diagnosed below):** each operator falls into one of two failure modes.
  1. **Redundant with `v3`:** `kappa_brake` (R² = 0.91 from the v3 12-D; r = −0.86 with `acf_30m`), `noc_floor` (R² = 1.00 vs `noc_mean`), `H_fast` (0.92) and `H_slow` (0.80). The "braking" and "fractal slope" physics is already captured by `acf_30m` + `acf_int_3h`, the low-noise Wiener–Khinchin estimators of the same quantity.
  2. **Not a stable trait (low day-to-day ICC):** `k_disp` (ICC 0.06–0.31), `tail_2h_1h` (0.05–0.11), `A_τ` (0.03–0.23), `delta_H` (0.15–0.37) and `dawn_slope` (0.14–0.23). Compare `noc_floor` at 0.50–0.59. Estimated from a single free-living day, these are mostly noise.
- **IR / β-cell / obesity:** no operator reliably helps any of the three families (§3). The 12-task benchmark **has no β-cell label**. The earlier innovation note wrongly referred to `shanghai_betacell`/`hall_betacell` tasks that don't exist. I added an *exploratory* HOMA-B bottom-tertile proxy, and nothing helps it either.

---

## 1. Protocol

| Item | Setting |
|---|---|
| Checkpoints | `a3_masktoken_{s42, s0, s1}/best.pt`, frozen; v3 12-D from `model.encode()` (4 Hadamard PCs + 8 prior-shrunk functionals) |
| Cohorts / tasks | `cgmacros` (4), `shanghai_split` (3), `hall` (5) = the standard 12 tasks |
| Probe | `eval_harness.probe_task` unchanged (StandardScaler + balanced LogReg, stratified 5-fold), probe seeds 0–9 → 30 (ckpt, seed) pairs per variant |
| Baseline reproduction | v3 in this script matches stored `models/eval/spectral_temporal_v3/*.json`: **max abs ΔPR-AUC = 1.1e-16** across 360 task-runs |
| New-operator shrinkage | Same as v3: day value → `μ_pretrain + cov_d·(f_d − μ_pretrain)`; undefined day → `μ_pretrain`; `μ_pretrain` = median over pretrain subjects (big_ideas_lab, colas_2019, azt1d, manchester only; no eval data) |
| Controls | 3 independent pure-noise columns (`+noise0..2`) |
| Exploratory (outside the 12-task mean) | `betacell_homab_low`: HOMA-B = 20·insulin/(FPG_mmol − 3.5), bottom tertile; cgmacros n = 45 (15+), hall n = 53 (18+) |

### Operator definitions (per day, 5-min grid, mg/dL)
- **Pre-processing for Deconv ops only:** mask-aware Gaussian smoothing (σ = 10 min, point valid if ≥60% of kernel weight is observed). Gaps of ≤2 missing slots are bridged linearly; see the cadence note below. `G_basal` = day's 10th percentile; g = s − G_basal; derivatives by central differences.
- `k_disp` = median over {g > 10, ġ < 0, g̈ ≥ 0} of −ġ/g (h⁻¹); requires ≥ 6 points.
- `kappa_brake` = Σ max(−g̈, 0)·ġ / Σ ġ² over {ġ > 0.25 mg/dL/min} (h⁻¹).
- `tail_2h_1h` = median over peaks (≥20 mg/dL above basal and the local max within ±90 min) of clip(g(+120m) / max(g(+60m), 5), 0, 2).
- `noc_floor` = mean glucose 01:00–05:00 (≥50% coverage). `dawn_slope` = OLS slope 04:00–07:00 (mg/dL/h, ≥50% coverage).
- **Fractal ops use only exact observed pairs (no smoothing or bridging):** V(τ) = ⟨Δ_τG²⟩ over Ω_τ (≥30 pairs), τ ∈ {15, 30, 45, 60, 120, 180} min. `H_fast` = ½·ln(V45/V15)/ln 3, `H_slow` = ½·ln(V180/V60)/ln 3, `delta_H` = H_fast − H_slow. `A_τ` = ⟨Δ_τG³⟩ / ⟨Δ_τG²⟩^1.5.

> [!WARNING]
> **Cadence bug found and fixed during the run.** Shanghai CGM is sampled every **15 min** (only every 3rd 5-min slot is observed). In the first pass every derivative-based Deconv operator was undefined for all Shanghai subjects: constant columns and Δ = 0.000 exactly. The fix bridges ≤2-slot gaps (native cadence, not sensor dropouts) for the Deconv ops only. All results below are from the fixed run. Any future derivative-based feature (in `model.py` or targets for Direction 3) must handle 15-min cadence explicitly.

---

## 2. Headline Results (3 ckpts × probe seeds 0–9)

| Variant | s42 | s0 | s1 | 3-ckpt 12-task | Δ12 vs v3 | (+/−) of 30 pairs | 11-task (no sh_ob) | Δ11 | ΔIR (2) | ΔObesity (3) | ΔObesity (2, no sh_ob) | Δβ-proxy (2, expl.) | task W/L (±0.002) |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|
| `v3` | 0.7341 | 0.7374 | 0.7341 | **0.7352** | — | — | 0.7541 | — | — | — | — | — | — |
| `+k_disp` | 0.7300 | 0.7306 | 0.7281 | 0.7296 | −0.0056 | 4/26 | 0.7496 | −0.0045 | −0.012 | −0.004 | +0.003 | −0.028 | 3/8 |
| `+kappa_brake` | 0.7344 | 0.7339 | 0.7366 | **0.7350** | **−0.0003** | 13/17 | **0.7548** | **+0.0007** | −0.007 | −0.009 | −0.008 | +0.003 | 2/8 |
| `+tail_2h_1h` | 0.7103 | 0.7159 | 0.7144 | 0.7135 | −0.0217 | 0/30 | 0.7396 | −0.0145 | −0.010 | −0.052 | −0.028 | −0.021 | 1/10 |
| `+noc_floor` | 0.7342 | 0.7342 | 0.7343 | 0.7342 | −0.0010 | 12/18 | 0.7545 | +0.0004 | +0.000 | −0.003 | +0.004 | −0.005 | 3/6 |
| `+dawn_slope` | 0.7057 | 0.7106 | 0.7066 | 0.7076 | −0.0276 | 0/30 | 0.7313 | −0.0228 | −0.016 | −0.048 | −0.032 | −0.011 | 0/11 |
| `+delta_H` | 0.7211 | 0.7226 | 0.7236 | 0.7224 | −0.0128 | 1/29 | 0.7417 | −0.0124 | −0.009 | −0.024 | −0.027 | −0.001 | 1/10 |
| `+A_15m` | 0.7274 | 0.7270 | 0.7304 | 0.7283 | −0.0069 | 3/27 | 0.7501 | −0.0040 | −0.010 | −0.015 | −0.003 | −0.025 | 3/7 |
| `+A_30m` | 0.7265 | 0.7269 | 0.7288 | 0.7274 | −0.0078 | 4/26 | 0.7499 | −0.0042 | −0.003 | −0.015 | +0.002 | −0.012 | 2/8 |
| `+A_1h` | 0.7201 | 0.7228 | 0.7227 | 0.7219 | −0.0133 | 1/29 | 0.7482 | −0.0059 | −0.000 | −0.035 | −0.004 | −0.003 | 3/8 |
| `+A_2h` | 0.7193 | 0.7204 | 0.7208 | 0.7202 | −0.0150 | 2/28 | 0.7410 | −0.0131 | −0.010 | −0.022 | −0.015 | −0.020 | 2/8 |
| `+A_3h` | 0.7156 | 0.7183 | 0.7184 | 0.7174 | −0.0178 | 3/27 | 0.7394 | −0.0147 | −0.010 | −0.039 | −0.033 | −0.017 | 1/10 |
| `+H_fast` (extra) | 0.7290 | 0.7339 | 0.7319 | 0.7316 | −0.0036 | 8/22 | 0.7532 | −0.0009 | −0.006 | −0.018 | −0.010 | −0.004 | 2/9 |
| `+H_slow` (extra) | 0.7230 | 0.7253 | 0.7225 | 0.7236 | −0.0116 | 0/30 | 0.7432 | −0.0109 | −0.004 | −0.017 | −0.016 | −0.006 | 0/9 |
| `+Deconv(5)` | 0.6832 | 0.6878 | 0.6841 | 0.6850 | −0.0502 | 0/30 | 0.7153 | −0.0388 | −0.036 | −0.094 | −0.054 | −0.055 | 1/11 |
| `+Fractal(6)` | 0.6966 | 0.7016 | 0.6993 | 0.6992 | −0.0360 | 0/30 | 0.7218 | −0.0323 | −0.021 | −0.069 | −0.066 | −0.035 | 1/10 |
| `+FractalCompact(3)` | 0.7111 | 0.7094 | 0.7131 | 0.7112 | −0.0240 | 0/30 | 0.7299 | −0.0242 | −0.012 | −0.032 | −0.037 | −0.025 | 0/11 |
| `+All(11)` | 0.6732 | 0.6707 | 0.6733 | 0.6724 | −0.0628 | 0/30 | 0.7011 | −0.0530 | −0.036 | −0.102 | −0.068 | −0.070 | 0/11 |
| `+noise0` (control) | 0.7254 | 0.7223 | 0.7353 | 0.7277 | −0.0076 | 10/20 | 0.7401 | −0.0140 | −0.008 | +0.003 | −0.027 | −0.004 | 1/11 |
| `+noise1` (control) | 0.7186 | 0.7323 | 0.7225 | 0.7245 | −0.0107 | 6/24 | 0.7445 | −0.0096 | −0.009 | −0.027 | −0.029 | +0.008 | 1/9 |
| `+noise2` (control) | 0.7157 | 0.7194 | 0.7277 | 0.7209 | −0.0143 | 2/28 | 0.7449 | −0.0092 | −0.006 | −0.044 | −0.031 | −0.019 | 2/9 |

> [!NOTE]
> The 30 pairs are not independent: the checkpoints share the 8 functionals and the fold splits per seed. Read "(+/−) of 30" as a consistency indicator, not a p-value. No selection-on-test concern arises because nothing was selected.

---

## 3. Per-Task Δ vs v3 (3-ckpt mean over probe seeds 0–9)

IR = `cgm/IR`, `hall/IR`. Obesity = `cgm/obesity`, `hall/obesity`, `sh/obesity` (4 positives). β = exploratory HOMA-B proxy.

| Variant | cgm/diab | cgm/lipid | **cgm/IR** | **cgm/obes** | hall/diab | hall/gt_sev | hall/lipid | **hall/IR** | **hall/obes** | sh/lipid | sh/hypo | **sh/obes** | *cgm/β* | *hall/β* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3` (abs) | 0.805 | 0.675 | 0.964 | 0.851 | 0.731 | 0.991 | 0.491 | 0.788 | 0.523 | 0.745 | 0.732 | 0.527 | 0.557 | 0.576 |
| `+k_disp` | +0.028 | −0.022 | −0.008 | −0.026 | +0.015 | −0.001 | −0.010 | −0.016 | **+0.033** | −0.006 | −0.034 | −0.019 | −0.024 | −0.033 |
| `+kappa_brake` | −0.012 | −0.008 | −0.005 | −0.004 | +0.024 | −0.002 | +0.001 | −0.009 | −0.011 | −0.017 | **+0.051** | −0.011 | +0.017 | −0.012 |
| `+tail_2h_1h` | −0.030 | −0.020 | −0.002 | −0.011 | −0.012 | −0.005 | +0.027 | −0.019 | −0.045 | −0.014 | −0.029 | −0.101 | −0.019 | −0.023 |
| `+noc_floor` | −0.007 | +0.015 | +0.005 | +0.007 | −0.004 | −0.001 | −0.004 | −0.004 | +0.001 | −0.003 | −0.001 | −0.016 | −0.005 | −0.005 |
| `+dawn_slope` | −0.019 | −0.041 | −0.015 | −0.033 | −0.027 | −0.013 | −0.001 | −0.017 | −0.031 | −0.019 | −0.035 | −0.080 | −0.015 | −0.008 |
| `+delta_H` | −0.023 | −0.028 | −0.008 | −0.029 | −0.023 | −0.003 | −0.019 | −0.011 | −0.025 | −0.001 | +0.034 | −0.017 | −0.004 | +0.003 |
| `+A_15m` | −0.008 | −0.014 | −0.005 | −0.001 | +0.002 | −0.000 | +0.003 | −0.015 | −0.005 | −0.022 | +0.020 | −0.039 | −0.011 | −0.040 |
| `+A_30m` | −0.006 | −0.017 | −0.003 | −0.002 | −0.001 | −0.002 | −0.005 | −0.003 | +0.006 | −0.021 | +0.010 | −0.048 | −0.000 | −0.023 |
| `+A_1h` | −0.003 | −0.023 | −0.006 | −0.021 | −0.001 | −0.002 | +0.026 | +0.005 | +0.012 | −0.025 | −0.029 | −0.095 | +0.010 | −0.015 |
| `+A_2h` | −0.008 | −0.006 | +0.002 | −0.030 | +0.003 | −0.001 | −0.016 | −0.022 | +0.001 | −0.022 | −0.045 | −0.037 | −0.008 | −0.033 |
| `+A_3h` | −0.016 | +0.023 | +0.002 | −0.023 | −0.003 | −0.007 | −0.021 | −0.022 | −0.042 | −0.009 | −0.041 | −0.052 | −0.019 | −0.014 |
| `+Deconv(5)` | −0.037 | −0.078 | −0.018 | −0.051 | +0.007 | −0.018 | −0.009 | −0.053 | −0.057 | −0.050 | −0.062 | −0.175 | −0.049 | −0.061 |
| `+Fractal(6)` | −0.051 | −0.025 | −0.000 | −0.046 | −0.028 | −0.007 | +0.010 | −0.041 | −0.086 | −0.053 | −0.029 | −0.076 | −0.038 | −0.033 |
| `+All(11)` | −0.051 | −0.073 | −0.001 | −0.072 | −0.024 | −0.027 | −0.037 | −0.072 | −0.063 | −0.080 | −0.082 | −0.171 | −0.060 | −0.079 |
| `+noise0..2` (range) | −0.019…0.000 | −0.014…+0.026 | −0.008…−0.005 | −0.019…−0.014 | −0.013…+0.007 | −0.004…−0.002 | −0.006…+0.006 | −0.014…−0.006 | **−0.047…−0.035** | −0.014…−0.008 | −0.022…−0.002 | −0.070…+0.064 | −0.030…+0.029 | −0.014…+0.001 |

### Family answers
- **Insulin resistance:** no operator helps. `cgm/IR` sits at a 0.964 ceiling, and `hall/IR` loses with every operator (best: `A_1h` +0.005, which is within noise). The IR-relevant physics (`kappa_brake` r = −0.57 / −0.40 with IR univariately, `H_fast` r = +0.66 / +0.40) is real but **already encoded** by `acf_30m` / `acf_int_3h` (R² 0.91 / 0.92).
- **Obesity:** `+k_disp` on `hall/obesity` (+0.033) is the only notable gain. `hall/obesity` is also the task where pure noise costs −0.035 to −0.047, so the gain relative to noise is about +0.07. But `k_disp` hurts `cgm/obesity` (−0.026), and its univariate sign **flips between cohorts** (diabetes: cgm r = −0.23, hall r = +0.20). That points to a sensor- or cohort-specific artifact, not transferable physiology. Treat it as a hypothesis, not a finding.
- **β-cell:** no label in the benchmark. On the exploratory HOMA-B proxy (itself weak: v3 0.557/0.576 vs ~0.33 prevalence), no operator helps consistently (`kappa_brake` +0.017 / −0.012). All univariate |r| with the proxy are ≤ 0.24. HOMA-B is fasting-state and confounded by FPG, so this is a very weak test of the β-cell hypothesis either way.
- **Incidental:** `kappa_brake` gives +0.051 on `sh/hypo` and `delta_H` +0.034. Biologically plausible (fast counter-regulatory braking), but it's a single task and not pre-registered.

---

## 4. Diagnostics: Why the Operators Failed

| Operator | Pretrain μ | ICC cgm | ICC sh | ICC hall | max r vs v3 functional | R² from v3 12-D | Failure mode |
|---|---:|---:|---:|---:|---|---:|---|
| `k_disp` | 0.60 h⁻¹ | 0.10 | 0.31 | 0.06 | −0.39 `acf_30m` | 0.42 | **unreliable** |
| `kappa_brake` | 0.91 h⁻¹ | 0.29 | 0.25 | 0.30 | −0.86 `acf_30m` | **0.91** | **redundant** |
| `tail_2h_1h` | 0.71 | 0.05 | 0.11 | 0.05 | −0.50 `acf_30m` | 0.36 | **unreliable** |
| `noc_floor` | 100.2 | 0.59 | 0.50 | 0.51 | +1.00 `noc_mean` | **1.00** | **redundant** |
| `dawn_slope` | −0.29 mg/dL/h | 0.18 | 0.23 | 0.14 | +0.36 `mean` | 0.27 | **unreliable** |
| `delta_H` | 0.42 | 0.15 | 0.37 | 0.21 | −0.47 `acf_int_3h` | 0.38 | **unreliable** |
| `A_15m` | 0.39 | 0.17 | 0.23 | 0.10 | +0.49 `acf_30m` | 0.43 | unreliable |
| `A_30m` | 0.38 | 0.17 | 0.21 | 0.12 | +0.45 `acf_30m` | 0.36 | unreliable |
| `A_1h` | 0.33 | 0.07 | 0.18 | 0.08 | +0.28 `acf_30m` | 0.20 | unreliable |
| `A_2h` | 0.18 | 0.05 | 0.10 | 0.09 | +0.19 `acf_int_3h` | 0.19 | unreliable |
| `A_3h` | 0.16 | 0.03 | 0.09 | 0.07 | −0.25 `noc_mean` | 0.21 | unreliable |
| `H_fast` | 0.77 | 0.52 | 0.29 | 0.46 | +0.86 `acf_30m` | **0.92** | redundant |
| `H_slow` | 0.35 | 0.34 | 0.39 | 0.21 | +0.87 `acf_30m` | **0.80** | redundant |

ICC = one-way ICC(1) of raw daily values within eval subjects (day-to-day trait reliability). R² = in-sample linear R² of the subject-level operator from the full v3 12-D (s42, pooled cohorts).

What this means:
1. **The fractal-slope and braking ideas aren't wrong; they are already in `v3`.** `H(τ₁,τ₂)` is a log-ratio of the structure function V(τ) = 2σ²(1 − ρ(τ)), so it is a deterministic function of the autocorrelation that `acf_30m` / `acf_int_3h` already summarise. `kappa_brake` is a curvature-to-velocity ratio, which for a smooth stationary process is governed by the same short-lag ACF shape. This matches the Direction 2 falsification criterion: "H_fast, H_slow, ΔH >95% explained by acf_30m/acf_int_3h…". Measured: 92% / 80% / 38% from v3 12-D. ΔH is less explained, but ΔH also fails the ICC gate (< 0.25 in 2 of 3 cohorts).
2. **The amplitude-invariant clearance operators are too noisy as single-day estimates.** `k_disp` and `tail_2h_1h` have ICC ≈ 0.05–0.3. In free-living data, meals overlap (stacked absorption violates the "autonomous decay" assumption). Also, the 10th-percentile `G_basal` is a crude baseline, and −ġ/g blows up as g → basal. The ACF integrates over ~250 pairs per lag. `k_disp` uses a median over a handful of decay points per day.
3. **Higher-order moments fail again.** `A_τ` (increment skewness) repeats the `spectral_temporal_v3` finding for `skew` / `vel_asym`: third moments of day-level increments have ICC < 0.25 and inject variance.
4. **Combinations lose superlinearly** (`+All(11)` −0.063 vs about −0.011 per noise column). With n ≈ 40–57 and an unpenalised-scale StandardScaler + LogReg(C = 1), every low-ICC column adds its own variance.

---

## 5. Status of the Phase-3 Hypotheses

| Hypothesis (from innovation_directions.md) | Status | Evidence |
|---|---|---|
| D1: amplitude-invariant `k_disp` adds orthogonal IR/β signal | **Not supported as a per-day readout feature.** Orthogonal (R² 0.42), but unreliable (ICC ≤ 0.31) and its sign is inconsistent across cohorts | §3, §4 |
| D1: `kappa_brake` captures first-phase braking | Real signal (IR r −0.57/−0.40) but **redundant** with `acf_30m` (R² 0.91) | §4 |
| D1: nocturnal floor / dawn slope | `noc_floor` ≡ `noc_mean`. `dawn_slope` is unreliable and worse than noise (consistent with the Family 3 failure in v3 notes) | §2, §4 |
| D2: crossover curvature ΔH adds beyond ACF | **Falsified at readout level** (−0.013, 1/30 positive; ICC 0.15–0.37) | §2, §4 |
| D2: multi-scale irreversibility A(τ) | **Falsified at readout level** (−0.007 to −0.018; ICC 0.03–0.23) | §2, §4 |

---

## 6. Implications for What We Build Next (no action taken)

1. **Put a reliability gate before any probe.** Any candidate operator should have ICC ≥ ~0.4 in at least 2 of 3 cohorts and R² from v3 < ~0.7 before it gets a probe slot. Ten minutes of diagnostics would have predicted this result.
2. **If D1 is revisited, estimate at the subject level, not the day level.** Pool clearance segments across all of a subject's days and fit one k_disp (or a shared bi-exponential kernel) per subject, rather than averaging noisy daily medians. Use a better baseline (rolling lower envelope) and exclude stacked-meal segments. This is the actual Deconv-SysID formulation (shared hₛ across days). Only the closed-form per-day shortcut was tested here.
3. **For Direction 3 (Physio-TER), this result matters directly:** low-ICC operators would be *bad pretraining targets*, because they reward encoding day-specific noise. The target bank should be filtered by ICC and cross-person transfer. That is effectively what TER's identity-disjoint ridge objective enforces, and what our hand-made bank lacked.
4. **The 12-D readout looks saturated for additive hand-crafted columns.** The ~−0.011 cost per noise column means further additive gains need either a swap (constant width, as v3 did) or a regularised readout (e.g., nested-CV C / group shrinkage). Bolting on more columns won't get there.
5. **Benchmark gap:** we have no β-cell label. Testing β-cell hypotheses properly needs OGTT-derived disposition / insulinogenic index (e.g., CGMacros or Hall OGTT time-courses if available). HOMA-B is a poor proxy.

---

## 7. Reproduction

```bash
.venv/bin/python -u scripts/diag_deconv_fractal.py > logs/diag_deconv_fractal.log 2>&1
.venv/bin/python scripts/summarize_deconv_fractal.py
```
Runtime is about 1 min on MPS (3 ckpts × 3 cohorts embedding + 21 variants × 30 pairs × 14 tasks).
