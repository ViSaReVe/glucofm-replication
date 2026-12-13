# Ideation v2: Breaking the 0.706 12-Task PR-AUC Ceiling

Date: 2026-10-18. Scope: **Ideation only (no implementation).**

---

## 0. Diagnosis: Why 0.706 Has Been a Hard Ceiling

Before ranking new directions, three empirical facts from our completed experiments explain *why* six consecutive families of changes (`bigger_encoder` `0.701`, `VICReg` `-0.109`, `td_causal` `-0.029`, `A3+T2D` `+0.004`, `A3+synthetic` `-0.003`, `Glucodensity` `0.692`) failed to beat A3's `0.706`:

1. **The `StandardScaler` + $p \gg N$ Paradox (Why Un-Collapsing Hurts):**
   - In [`scripts/eval_harness.py`](scripts/eval_harness.py#L186-L190), every task is scored by `StandardScaler()` followed by `LogisticRegression(C=1.0, class_weight="balanced")` on $N_{\text{train}} \approx 30\text{–}45$ subjects with $p = 128$ features.
   - In A3 (`effective rank ~1.10`), PC1 (`mean glucose`, $R^2 = 0.995$) carries `93%–97%` of subject variance and PCs 2–5 carry `3%–7%` (encoding postprandial excursion shape and variability). Because all 128 coordinates are heavily collinear combinations of those top 2–5 latent factors, L2 logistic regression at $C=1.0$ acts as an implicit ensemble over those shared directions.
   - Whenever an auxiliary loss (`VICReg`, `Glucodensity`) or wider readout (`regime_pool` 512-D) forces variance into more orthogonal dimensions, `StandardScaler` inflates every new low-SNR direction to **unit variance (`std = 1.0`)**, handing the $C=1.0$ linear probe dozens of orthogonal degrees of freedom to overfit on 36 training subjects.
2. **Task-Level Complementarity Between A3 (`0.706`) and the 6-D Control (`0.668`):**
   - A3 beats the 6-feature handcrafted control (`mean`, `SD`, `CV`, `%<70`, `%70–180`, `%>180`) on **8 of 12 tasks**, with large margins on metabolic/shape tasks: `cgmacros/obesity` (`0.871` vs `0.701`, **`+0.170`**), `shanghai_split/obesity` (`0.510` vs `0.206`, **`+0.304`**), `cgmacros/hyperlipidemia` (`0.649` vs `0.577`, **`+0.072`**), `hall/obesity` (`+0.046`), and `hall/hyperlipidemia` (`+0.035`).
   - A3 loses to the 6-feature control on **4 tasks** where clinical labels are direct functions of glycemic threshold/level (`cgmacros/diabetes` `0.776` vs `0.839`, `shanghai_split/hypoglycemia` `0.668` vs `0.728`, `shanghai_split/hyperlipidemia` `0.729` vs `0.764`, `hall/insulin_resistance` `0.731` vs `0.767`). Simply matching the 6-D control on those 4 tasks while retaining A3's edge on the other 8 yields **`0.722` (`+0.016`)** immediately.
3. **Why Naive Concatenation Failed (`proposal1_level_diagnostic.md`):**
   - Appending the 6 control features to the 128-D A3 vector (`134-D`) scored `0.752` on `cgmacros/diabetes` (worse than both `0.776` and `0.840`) because `StandardScaler` + isotropic L2 penalty gave the 128 embedding coordinates **$21.3\times$ more total weight** ($128 : 6$) than the 6 summary statistics.

---

## Ranked Approaches (Ordered by Expected Value)

| Rank | Approach | Category | Requires Retraining? | Works with Unmodified `eval_harness.py`? | Expected $\Delta$ vs `0.706` | Compute Cost |
|---:|---|---|---|---|---:|---|
| **1** | **Spectral Bottleneck + Explicit Glycemic Functional Readout (`A3-TopK + PhysioStats`)** | Feature combination + readout geometry | **No** (can run on frozen A3 ckpts) | **Yes** (inside `model.encode()`) | **`+0.015` to `+0.030`** (`0.721–0.736`) | ~15 min (eval only) |
| **2** | **Cross-Day Subject-Contrastive Pretraining (`SubjCL` / Multi-Day InfoNCE)** | Pretraining objective (non-JEPA) | Yes (3 seeds $\times$ 150 ep) | **Yes** | **`+0.012` to `+0.025`** (`0.718–0.731`) | ~35 min (MPS) |
| **3** | **Excursion-Triggered Quantile & Dispersion Aggregation (`Multi-Moment Day/Hour Readout`)** | Probe / aggregation innovation | **No** (frozen A3) or light head | **Yes** (if spectral-compressed in `encode()`) | **`+0.010` to `+0.022`** (`0.716–0.728`) | ~20 min |
| **4** | **Direct Physiological System-Identification Pretraining (`PhysioSysID`)** | Pretraining objective (non-JEPA) | Yes (3 seeds $\times$ 150 ep) | **Yes** | **`+0.010` to `+0.025`** (`0.716–0.731`) | ~40 min |
| **5** | **Pretrain-Cohort Clinical & Meal/Insulin Multi-Task Distillation (`WeakSup-MT`)** | Data + supervision strategy | Yes (3 seeds $\times$ 150 ep) | **Yes** | **`+0.010` to `+0.025`** (`0.716–0.731`) | ~40 min |
| **6** | **Native 5-Minute Multi-Scale Dilated TCN / SSM with Event-Query Pooling (`ChronoConv`)** | Architecture innovation | Yes (3 seeds $\times$ 150 ep) | **Yes** | **`+0.008` to `+0.020`** (`0.714–0.726`) | ~45 min |
| **7** | **Rough-Path Log-Signature & Wavelet Scattering Hybrid (`SigScatter-CGM`)** | Non-parametric / mathematical prior | **No** (analytic transform) | **Yes** (inside `model.encode()`) | **`+0.008` to `+0.018`** (`0.714–0.724`) | ~15 min |

---

### 1. Spectral Bottleneck + Explicit Glycemic Functional Readout (`A3-TopK + PhysioStats`)
*Category: Feature combinations (A3 + handcrafted) & Probe geometry*

- **Core idea:** Inside `model.encode(values, mask)`, project the 128-D A3 representation onto its **top $k$ pretraining principal components** ($k \in \{4, 6, 8\}$, fit unsupervised on the 4 pretraining shards only, capturing $>99.5\%$ of A3 variance while eliminating the ~120 near-zero-variance noise dimensions that `StandardScaler` inflates) and concatenate a compact set of **explicitly computed per-window physiological functionals** (mean, SD, CV, `%<70`, `%70–180`, `%>180`, postprandial spike velocity $\max \Delta G_{30\text{m}}$, and nocturnal 02:00–06:00 baseline). Because the output dimensionality is $D = k + 8 \approx 12\text{–}16$ instead of $134$, `eval_harness.py`'s unmodified `StandardScaler + LogisticRegression(C=1)` gives balanced weight to both explicit glycemic burden and A3's learned shape PCs (`PC2–5`) without $p \gg N$ overfitting.
- **Why it might work given our failures:**
  1. `proposal1_level_diagnostic.md` proved two things: (a) A3 loses `-0.063` on `cgmacros/diabetes` only because `C=1` on 128 unit-scaled features under-regularizes the 120 noise directions (`C=0.01` immediately recovered `0.841`), and (b) 134-D concatenation failed (`0.752`) because 128 embedding dimensions drowned out the 6 stats by $21:1$.
  2. `hall_obesity_mechanism.md` (§2–3) proved that A3's non-level discriminative signal resides in **PCs 2–5** (`PC2–5` alone carried `+0.041` on Hall obesity, while dims 11–128 added noise).
  3. Compressing the A3 embedding to its top $k \approx 5$ pretrain PCs and pairing it with $6\text{–}8$ explicit stats fixes the dimensionality ratio ($5 : 6$ instead of $128 : 6$) and keeps total $p \approx 11 \ll N_{\text{train}}$ (`36`), all while requiring **zero modifications to `scripts/eval_harness.py`** and **zero retraining** for the initial test.
- **Key risk:** Because `embed_subjects()` in `eval_harness.py` averages `model.encode()` across a subject's days, any day-level summary functional computed inside `encode()` is averaged across days rather than pooled over concatenated readings (though for mean, `%<70`, `%70–180`, and `%>180`, the day-mean is nearly identical to the pooled-reading statistic, and missing-hour weighting can be scaled by observed fraction).

---

### 2. Cross-Day Subject-Contrastive Pretraining (`SubjCL` — Multi-Day InfoNCE / VICReg-Invariance Across Days)
*Category: Different pretraining objectives (not JEPA variants)*

- **Core idea:** Replace within-day masked token prediction (JEPA) with a **subject-level contrastive objective (InfoNCE / NT-Xent over day embeddings)** where two distinct 24h windows $(x_{s, d_1}, x_{s, d_2})$ sampled from different days of the *same* pretraining subject $s$ form a positive pair, and windows from other subjects in the batch form negatives (with hard negative mining among subjects with similar mean glucose). Optionally retain a lightweight raw-patch reconstruction loss so local waveform fidelity is preserved.
- **Why it might work given our failures:**
  1. Every downstream task in our 12-task table is a **time-invariant subject phenotype** (`HbA1c`, `HOMA-IR`, `SSPG`, `BMI`, `Triglycerides/LDL`, `Glucotype`), yet JEPA's masked-latent + TD losses only reward predicting one hour from neighboring hours *within the same day* — a task trivially dominated by daily mean glucose (`PC1 = 95%` variance).
  2. Two subjects with the same mean glucose (`130 mg/dL`) can have completely different metabolic phenotypes (e.g., insulin-resistant late postprandial hang vs healthy fast clearance). Across multiple days, a subject's meal-response decay constant, nocturnal hepatic glucose output, and glycemic variability are **consistent subject-specific invariants**.
  3. Specifically contrasting *different days of the same subject* against *other subjects at similar glucose levels* forces the encoder to allocate variance to **person-identifying kinetic signatures** beyond mean glucose, directly addressing why `VICReg` and `Glucodensity` failed (they added variance, but not *subject-discriminative* variance).
- **Key risk:** Our 4 pretraining shards have `266` subjects with uneven day counts (`manchester` has ~92 days/subject, `azt1d` ~23 days/subject, `big_ideas_lab` ~7 days/subject, `colas_2019` 1–2 days/subject). If not stratified or paired with split-day views (e.g., odd vs even hours for 1-day `colas_2019` subjects) and sensor-jitter augmentations, the contrastive loss could partially shortcut on cohort/sensor artifacts (`Dexcom G6` vs `Medtronic iPro2`).

---

### 3. Excursion-Triggered Quantile & Between-Day Dispersion Readout (`Multi-Moment Aggregation`)
*Category: Probe / aggregation innovations (breaking the 24h-mean and day-mean ceiling)*

- **Core idea:** Replace uniform 48-token mean pooling (`ctx.mean(dim=1)`) and uniform across-day averaging with a **regime-conditioned quantile/moment readout**: within each day, pool tokens weighted by physiological regime (fasting trough `10th percentile` hours, postprandial excursion `90th percentile` hours, and rate-of-change $|\Delta G|$ hours), and across a subject's days, summarize both the **subject mean** and **between-day 90th-percentile / IQR** after projecting onto the top $k=4$ pretrain latent axes.
- **Why it might work given our failures:**
  1. In `regime_pool.md`, fixed clock-hour windows (`00–06, 06–12, 12–18, 18–24`) failed (`-0.031`) for two clear reasons: (a) subjects eat at different clock hours, so fixed clock windows still smear meal spikes into baseline hours, and (b) concatenating 4 windows multiplied probe dimension to `512-D` on 36 subjects.
  2. In `day_agg.md`, replacing the day-mean with `max` or `top-3 glucose days` hurt overall because it discarded baseline days, **yet `max` and `top-3` produced massive gains on lipid tasks**: **`+0.070` to `+0.171` on `cgmacros/hyperlipidemia`** and **`+0.071` to `+0.163` on `hall/hyperlipidemia`**. Why? Because postprandial hypertriglyceridemia and insulin-resistant excursions manifest most strongly during a subject's *highest-challenge meals/days*, which uniform 24h $\times$ 10-day averaging washes out by a factor of ~10.
  3. Conditioning pooling on **glucose level/derivative quantiles** (rather than clock time) and compressing each regime into its top 3–4 pretrain PCs keeps total dimension $p \le 16$ while preserving both baseline fasting state and worst-excursion kinetics.
- **Key risk:** Quantile-selected token pooling inside `model.encode()` can be sensitive to sensor dropout if a day has $<50\%$ observed hours; weighting by observed mask coverage is essential.

---

### 4. Direct Physiological System-Identification Pretraining (`PhysioSysID`)
*Category: Different pretraining objectives (not JEPA variants)*

- **Core idea:** Eliminate the EMA target encoder and latent-predicting-latent bootstrap altogether. Instead, mask contiguous 2-to-4 hour meal/fasting blocks and train the online encoder to directly predict **explicit physiological kinetic functionals of the masked/future trajectory in physical units**: (1) multi-horizon glucose increments $\Delta G(\tau)$ at $\tau \in \{+30, +60, +120, +180\}$ min, (2) post-peak exponential decay rate (effective glucose disappearance constant $k_G$ after local maxima), (3) area-under-the-excursion-curve above the 2-hour preceding baseline ($\text{iAUC}_{0\text{–}120}$), and (4) dawn-phenomenon slope (03:00–08:00).
- **Why it might work given our failures:**
  1. `architecture-diagnosis.md` (§1.6) uncovered a fundamental pathology of our EMA-JEPA setup: every run (`A3`, `bigger_encoder`, `synth`, `sixshard`) hits a training-loss minimum around `3,400–3,900` steps and then diverges as the online and EMA target representations co-adapt, while collapsing 95% of variance onto a single mean-glucose direction.
  2. Clinical phenotypes like `insulin_resistance` (`HOMA-IR` in CGMacros, gold-standard `SSPG` in Hall, where A3 trails control `0.731` vs `0.767`) and `glucotype_severe` are mechanistically defined by **glucose disposal kinetics** ($\text{iAUC}$, time-to-baseline recovery, and post-peak clearance slope) — the exact parameters of the Bergman minimal model.
  3. Regressing fixed, physically grounded kinetic targets cannot suffer from EMA target collapse or step-3500 instability, and guarantees that the encoder's latent axes encode excursion slope, recovery half-time, and nocturnal drift alongside mean level.
- **Key risk:** Derivative and decay-rate targets computed on raw 5-minute CGM traces are noisy when sensor readings jitter or have gaps; targets must be computed from spline/Savitzky-Golay smoothed segments and masked wherever observation coverage in the target window is $<75\%$.

---

### 5. Pretrain-Cohort Multi-Task Clinical & Meal/Insulin Distillation (`WeakSup-MT`)
*Category: Data & supervision strategies (using labels/events already on disk in pretraining cohorts)*

- **Core idea:** Keep the strict subject-disjoint evaluation barrier (`0` overlap with `cgmacros`, `shanghai_split` eval, and `hall`), but replace purely self-supervised pretraining with **weakly-supervised multi-task pretraining** using the rich clinical, demographic, meal, and insulin metadata *already present on disk* for our pretraining subjects (`colas_2019/clinical_data.txt`: `202` subjects with BMI, HbA1c, fasting glycemia, age, T2D follow-up; `big_ideas_lab`: HbA1c + timestamped meal macros; `manchester`: `UoMBMI.csv` + hourly insulin boluses, carbs, fat, steps; `azt1d`: exact insulin bolus & carb timestamps; `shanghai_t2dm` train split: `70` subjects with BMI, lipids, hypoglycemia, meals). Attach masked linear auxiliary heads during pretraining to predict these subject-level labs and hour-level meal/insulin events alongside the self-supervised loss.
- **Why it might work given our failures:**
  1. Adding unlabeled data (`A3+T2D` `+0.004`, `A3+synthetic` `-0.003`) failed because adding more unlabeled days to a self-supervised objective that prefers a 1-D mean-glucose representation simply converges to the same 1-D representation.
  2. Why does the 128-D embedding struggle on ` obesity`, `hyperlipidemia`, and `insulin_resistance` under a 36-subject linear probe? Because unsupervised pretraining has no incentive to place BMI-, lipid-, or meal-response-relevant features into the top principal components (`PC1–5`).
  3. By supervising auxiliary heads on the **pretraining subjects'** own BMI (`colas_2019` + `manchester` + `shanghai_train` $\approx 295$ subjects), HbA1c (`colas_2019` + `big_ideas_lab`), and hourly carbohydrate/bolus events (`manchester` + `azt1d` + `big_ideas_lab`), we directly force the encoder's dominant variance directions to align with metabolic phenotypes and meal excursions before freezing the encoder for out-of-cohort evaluation.
- **Key risk:** Because each pretraining cohort records a partially overlapping subset of labels (e.g., `colas_2019` has BMI/HbA1c; `azt1d` has carbs/insulin), naive multi-task losses could teach the encoder to classify *which cohort* a trace came from (`iPro2` vs `Dexcom G6`) and use cohort-level label priors; losses must be computed *within-cohort* (cohort-centered targets or adversarial cohort invariance).

---

### 6. Native 5-Minute Multi-Scale Dilated Conv / SSM Backbone (`ChronoConv`)
*Category: Architectures we haven't tried*

- **Core idea:** Replace the 1-hour patchified (`12`-step linear patch) 48-token Transformer and its fixed 2-hour moving-average decomposition with a **native 5-minute resolution ($L=288$) multi-branch dilated depthwise-separable ConvNet / State-Space (`ModernTCN` / `Mamba`) backbone** with parallel receptive fields at `15 min` (first-phase inflection), `45 min` (postprandial rise), `2 h` (clearance tail), and `8 h` (nocturnal basal drift), followed by **channel-wise generalized-mean (GeM) pooling** ($(\frac{1}{T}\sum |h_t|^{p_c})^{1/p_c}$ with learnable power $p_c \in [1, 4]$ per channel) and a low-dimensional bottleneck ($d_{\text{out}} = 16$).
- **Why it might work given our failures:**
  1. In `bigger_encoder.md`, scaling the 48-token Transformer $4.2\times$ (`625K -> 2.64M` params, 6 layers, 256-D) yielded `0.701` (`-0.005` vs A3) with the exact same effective rank (`1.081` vs `1.054`), proving that **Transformer depth/width over 1-hour patches is not the bottleneck**.
  2. The information lost before the Transformer even starts is sub-hourly morphology: patching 12 five-minute steps with a single linear layer after an acausal 2-hour moving average destroys fine inflection geometry (the rapid 15–30 min rise slope $\dot{G}_{\max}$ vs biphasic postprandial oscillation that distinguishes normal first-phase insulin secretion from early insulin resistance in Hall's `SSPG` and `glucotype` tasks).
  3. Learnable GeM pooling ($p_c > 1$) smoothly interpolates between mean pooling ($p=1$, optimal for HbA1c/diabetes) and peak pooling ($p \to \infty$, which gained `+0.070` to `+0.171` on hyperlipidemia in `day_agg.md`) on a per-channel basis, while a $16\text{-D}$ output bottleneck prevents `StandardScaler` noise inflation at eval time.
- **Key risk:** A 5-minute convolutional architecture without explicit hour-of-day tokens can lose circadian phase information (e.g., distinguishing a 04:00 dawn rise from a 19:00 dinner spike) unless sinusoidal time-of-day channels $(\sin \frac{2\pi t}{288}, \cos \frac{2\pi t}{288})$ are concatenated at the input.

---

### 7. Rough-Path Log-Signature & Multi-Scale Wavelet Scattering Transform (`SigScatter-CGM`)
*Category: Non-parametric mathematical trajectory descriptors (zero-collapse prior)*

- **Core idea:** Construct an analytical, training-free (or hybrid) trajectory representation inside `model.encode()` by augmenting the time series $X_t = (t/288, G_t, \dot{G}_t, m_t)$ and computing its **depth-3 truncated path log-signature** over dyadic intervals (full day + 4 six-hour dyadic sub-intervals) alongside **1st- and 2nd-order 1D Morlet wavelet scattering coefficients**, compressed via unsupervised pretrain-shard ridge/PCA whitening into a compact 16-to-24 dimensional descriptor paired with A3's top 4 PCs.
- **Why it might work given our failures:**
  1. Every neural auxiliary objective we tried either collapsed to 1-D mean glucose (`A3`, `bigger_encoder`, `td_causal`) or un-collapsed into meaningless orthogonal directions (`glucodensity_s42` raised rank to `1.54`, but its PC2 had $R^2 \le 0.010$ with SD, CV, TIR, TBR, and TAR, dropping 12-task PR-AUC to `0.692`).
  2. Path signatures (Iterated Chen integrals $\int_{0 < t_1 < \dots < t_k < T} dX_{t_1} \otimes \dots \otimes dX_{t_k}$) have a unique mathematical property critical for CGM: the **2nd-order Lévy area** between $(G_t, \dot{G}_t)$ directly measures **time-reversal asymmetry (hysteresis)** — i.e., whether glucose rises fast and decays slowly (insulin resistance / impaired glucose tolerance) versus symmetric rise and fall, while remaining invariant to time-warping (when the meal occurred).
  3. Wavelet scattering coefficients capture multi-scale oscillatory energy (ultradian 1–3h pulses vs circadian 24h cycle) with guaranteed Lipschitz stability to deformation and **zero possibility of neural representation collapse**.
- **Key risk:** Higher-order path signatures are sensitive to missing data gaps (`19.5%` missingness in pretrain shards and variable missingness in Shanghai/Hall); linear or spline interpolation across missing gaps must be paired with an explicit cumulative-observation channel so interpolated flat segments are not misread as physiological stability.

---

## Summary Recommendation: What to Test First

1. **Immediate Zero-Retraining Gate (Approach 1 — `A3-TopK + PhysioStats`):**
   - Because Approach 1 requires **no retraining** and can be evaluated directly on the 3 existing frozen A3 checkpoints (`a3_masktoken`, `a3_masktoken_rep1`, `a3_masktoken_s42`) across probe seeds `0–9`, it can falsify or confirm within **15 minutes** whether combining A3's top-$k$ latent shape components (`PC1–5`) with explicit glycemic summary functionals inside a low-dimensional ($p \approx 12$) readout breaks `0.720+` on the unmodified harness.
2. **Highest-EV Pretraining Experiment (Approach 2 + Approach 5 — `SubjCL` with Pretrain-Cohort Weak Supervision):**
   - For retraining, abandon within-day EMA-latent self-prediction (which structurally collapses onto daily mean glucose) and train a paired 3-seed run combining **cross-day subject-contrastive invariance (`SubjCL`)** with **within-cohort auxiliary heads on the pretraining shards' existing BMI/HbA1c/meal logs (`WeakSup-MT`)** and a compact ($d_{\text{out}} = 16\text{–}32$) output projection so the unmodified $C=1$ linear probe is never starved by $p \gg N$.
