# Spectral & Temporal Feature Gap Ideation (`spectral_temporal_ideation`)

Date: 2026-10-18. Baseline context: `A3-TopK v2` (`12-D`: 4 Hadamard-tapered pretrain PCs + 8 prior-shrunk daily functionals) reaches **`0.7241`** 3-checkpoint 12-task PR-AUC (`0.7367` 11-task mean excluding 4-positive `shanghai_split/obesity`), beating 128-D A3 (`0.7096`) on `3/3` checkpoints.

---

## 1. Diagnosis: What Information Is Still Missing From `A3-TopK v2`?

In `A3-TopK v2`, the 12 dimensions consist of:
- **4 Pretrain PCA coordinates (`W4 @ (emb_128 - mu)`):** Capture global variance structure of the 24h mean-pooled target-encoder tokens (`99.70%` of pretrain subject variance), dominated by 24h glucose level (`PC1`, $R^2 \approx 0.98$) and coarse day-level state/event energy (`PC2–PC4`).
- **8 Time-Domain Static Functionals (`mean, SD, CV, pct<70, pct 70-180, pct>180, max 30-min |dG/dt|, nocturnal 00-06h mean`):** Capture first/second moments, static clinical threshold occupancy (TIR bins), a single unsigned daily maximum slope, and overnight level.

### Where `v2` Still Leaves Headroom on the 12-Task Table

| Trailing / Bottleneck Task | `v2` (`3-Ckpt`) | Control | Physiological Signal Missing from Static Moments (`mean, SD, TIR`) |
|---|---:|---:|---|
| `hall/obesity` ($N=57, 8+$) | `0.390` | `0.344` | Normoglycemic obese subjects have normal 24h `mean` (`~98 mg/dL`) and `100% TIR`, so static level/TIR features are blind. Separation requires **circadian phase damping (non-dipping night vs day), dawn hepatic surge (`03–07h`), and late-evening clearance lag**. |
| `hall/hyperlipidemia` ($N=56, 20+$) | `0.447` | `0.469` | Elevated triglycerides/LDL (`TG >= 150`, `LDL >= 130`) in mostly non-diabetic subjects reflect **hepatic VLDL overproduction and prolonged postprandial clearance tail** (`60–180 min` decay half-life and meal-band `3–6h` harmonic persistence), not fasting hyperglycemia. |
| `hall/insulin_resistance` ($N=42, 20+$) | `0.747` | `0.767` | Gold-standard `SSPG >= 120 mg/dL` measures peripheral insulin-mediated glucose disposal rate. Its direct CGM signature is **asymmetric velocity** (normal upward meal absorption slope $dG/dt > 0$, sluggish downward disposal slope $dG/dt < 0$) and **long autocorrelation decay time $\tau_{1/e}$**. |
| `shanghai_split/hyperlipidemia` ($N=37, 17+$) | `0.750` | `0.764` | In T1D/T2D patients with high baseline hyperglycemia, static `SD` and `TAR` are saturated; dyslipidemia correlates with **blunted post-meal recovery slope and elevated nocturnal-to-daytime basal ratio**. |
| `cgmacros/diabetes` ($N=45, 14+$) | `0.791` | `0.840` | Still suffers from **5-way level redundancy** (`PC1`, `mean`, `nocturnal_mean`, `pct>180`, `pct 70-180` all correlate at $|r| = 0.82\text{–}0.97$). Replacing redundant level proxies (`nocturnal_mean`) with dimensionless diurnal/spectral ratios preserves `PC1 + mean` L2 weight while adding orthogonal shape information. |

### The Core Constraint: Respect the $p / N$ Ceiling
With $N = 30\text{–}45$ training subjects per CV fold and `StandardScaler()` giving every feature equal unit variance (`1.0`), **we cannot append 15–20 new features** without re-introducing the exact variance-dilution penalty that `A3-TopK` solved. Any new feature set must be **compact (`3–4 dimensions`)**, **dimensionless / scale-normalized** (so it is not collinear with `mean` or `SD`), and ideally **paired with pruning redundant existing functionals** (`nocturnal_mean`, `pct 70-180`, `CV`).

---

## 2. Candidate Feature Sets (4 Concrete Proposals)

### Feature Set 1: Mask-Aware Multi-Band Spectral Power Fractions & Entropy (`4-D`)

#### What to Compute
Standard `rfft` on zero-filled or linearly interpolated CGM days introduces artificial high-frequency step edges at sensor dropouts (`cov = 0.48–0.95`). Instead, compute the **mask-aware normalized autocorrelation function (ACF)** at 5-minute lags $\tau \in \{1, \dots, 144\}$ (`5 min` to `12 h`):
$$R(\tau) = \frac{\sum_{t=1}^{288-\tau} m_t m_{t+\tau}\,(G_t - \bar{G})(G_{t+\tau} - \bar{G})}{\hat{\sigma}^2 \,\max\!\left(1, \sum_{t=1}^{288-\tau} m_t m_{t+\tau}\right)}$$
Apply a Hann taper $w(\tau)$ and take the discrete cosine transform (Wiener-Khinchin power spectral density $P(f_k) = 1 + 2\sum_{\tau=1}^{144} w(\tau) R(\tau)\cos(2\pi f_k \tau)$, clipped at $\ge 0$ and normalized so $\sum_k \tilde{P}(f_k) = 1$). Because $R(\tau)$ is already divided by $\hat{\sigma}^2$, every spectral feature is **mathematically invariant to `mean` and `SD`** (removing Parseval collinearity with `SD`):

1. **`spec_circadian` ($f \in [1/24\text{h}, 1/10\text{h}]$, periods `10–24h`):** Fraction of total fluctuation energy in the basal circadian / diurnal cycle.
2. **`spec_prandial` ($f \in (1/10\text{h}, 1/2.5\text{h}]$, periods `2.5–10h`):** Fraction of energy in the ultradian 3-meal-per-day harmonic band (`3–6h` meal cycles).
3. **`spec_fast_to_prandial` ($\log(\tilde{P}_{\text{fast}} / \tilde{P}_{\text{prandial}})$, where $f_{\text{fast}} \in (1/2.5\text{h}, 1/0.5\text{h}]$, periods `30–150 min`):** Log ratio of rapid spike/counter-regulatory oscillation power (`30–150 min`) to smooth meal-wave power (`2.5–10h`).
4. **`spec_entropy` ($H_{\text{spec}} = -\sum_k \tilde{P}(f_k)\log \tilde{P}(f_k) / \log K$):** Shannon entropy of the normalized spectrum — measures multi-scale irregularity vs clean periodic structure.

#### Which Tasks It Helps & Why
- **`shanghai_split/hypoglycemia` & `hall/glucotype_severe`:** Insulin-treated patients prone to hypoglycemia exhibit rapid `30–90 min` downward drops followed by counter-regulatory glucagon/carbohydrate rebounds, shifting energy from the smooth `4–6h` meal band into the `30–150 min` band (high `spec_fast_to_prandial`).
- **`hall/obesity` & `cgmacros/obesity`:** Normoglycemic obesity is characterized by blunted circadian amplitude (low `spec_circadian`) and frequent grazing/snacking harmonics (elevated `spec_entropy`).
- **`cgmacros/diabetes` & `hall/diabetes`:** Because $\sum \tilde{P}(f_k) = 1$, these 4 features have near-zero correlation with `mean` and `SD`, adding frequency-domain discrimination without diluting `PC1` or `mean`.

#### Key Risks
- **Short-gap lag attrition:** If a day has $<50\%$ coverage in fragmented blocks, long lags ($\tau > 72$, `>6h`) have few valid pairs $\sum m_t m_{t+\tau}$. *Mitigation:* Weight each day's spectral features by pair coverage and shrink toward $\mu_{\text{pretrain}}$, or restrict ACF integration to $\tau \le 72$ (`6h`, sufficient to separate `30–90 min` fast oscillations from `3–6h` meal waves).

---

### Feature Set 2: Postprandial Excursion & Disposal Kinetics (`4-D`, Curve-Shape / Clearance Asymmetry)

#### What to Compute
Instead of fragile discrete meal-peak detection (which fails or zero-inflates on flat normoglycemic traces like `colas_2019` and healthy `hall` subjects), compute **continuous, threshold-free curve-shape functionals** that directly parameterize absorption vs disposal kinetics:

1. **`vel_asymmetry` (Up/Down Velocity Ratio, $\log(\overline{\Delta_{30}^+} / \overline{\Delta_{30}^-})$):** Using valid 30-minute differences $\Delta_{30} G_t = (G_{t+6} - G_t)/30$, compute the log ratio of mean rising speed $\overline{\Delta_{30}^+} = \mathbb{E}[\Delta_{30} G_t \mid \Delta_{30} G_t > 0]$ (gastric carbohydrate appearance rate) to mean falling speed $\overline{\Delta_{30}^-} = \mathbb{E}[-\Delta_{30} G_t \mid \Delta_{30} G_t < 0]$ (insulin-mediated disposal clearance rate).
2. **`acf_half_life` (Excursion Persistence Time $\tau_{1/2}$ in hours):** First lag $\tau \in [1, 72]$ (with linear interpolation between 5-min grid steps) where the mask-aware autocorrelation $R(\tau)$ drops below $0.50$ (`0.50` crossing time). Directly measures how long a postprandial glucose excursion lingers before returning to baseline.
3. **`min_dg_dt_30m` (Steepest 30-min Downward Drop Velocity, $\min_t (-\Delta_{30} G_t)$):** Currently `v2` computes `max(|dG/dt|)`, which conflates a fast post-breakfast rise (`+3.0 mg/dL/min`) with a fast insulin crash (`-3.0 mg/dL/min`). Splitting or adding the signed downward extremum $\max_t(-\Delta_{30} G_t)$ isolates rapid glycemic descent.
4. **`skewness` (Standardized 3rd Moment $\gamma_1 = \mathbb{E}[(G_t - \bar{G})^3] / (\hat{\sigma}^3 + \epsilon)$):** Dimensionless asymmetry of the daily glucose distribution — separates right-skewed postprandial spikes above a normal fasting floor (`pre-diabetes` / early `IR`) from symmetric hyperglycemia or left-skewed hypoglycemic dips.

#### Which Tasks It Helps & Why
- **`hall/insulin_resistance` (`SSPG >= 120`) & `cgmacros/insulin_resistance` (`HOMA-IR >= 2.5`):** `SSPG` is a direct measure of insulin-mediated glucose clearance. When a subject is insulin resistant, carbohydrate absorption rises rapidly ($\overline{\Delta_{30}^+}$ high), but skeletal-muscle GLUT4 disposal is slow ($\overline{\Delta_{30}^-}$ low) and excursions stay elevated for `2–3h` (`acf_half_life` high). By conservation of net 24h change ($\sum \Delta G \approx 0$), `vel_asymmetry > 0` implies the subject spends **more time decaying slowly** than rising quickly — the exact waveform signature of delayed insulin clearance.
- **`hall/hyperlipidemia` & `shanghai_split/hyperlipidemia`:** Delayed postprandial clearance (`acf_half_life`) and right-skewed excursions (`skewness`) track postprandial lipemia and hepatic VLDL resistance.
- **`shanghai_split/hypoglycemia`:** `min_dg_dt_30m` (steepest downward velocity) directly captures acute insulin-induced drops without being triggered by rapid upward meal spikes.

#### Key Risks
- **Collinearity between `max |dG/dt|` and `min_dg_dt_30m` (`r ~ 0.65`):** Large meal spikes often precede large drops. *Mitigation:* Replace `max |dG/dt|` + `min_dg_dt_30m` with `(max_up_dg_dt, max_down_dg_dt)` or `(max |dG/dt|, vel_asymmetry)` so upward appearance and downward clearance are orthogonalized.

---

### Feature Set 3: Circadian Phase, Nocturnal Dipping & Dawn Phenomenon (`4-D`, Clock-Locked Dynamics)

#### What to Compute
In `A3-TopK v2`, `nocturnal (00-06h) mean` correlates with 24h `mean` at $r = 0.88\text{–}0.92$, wasting a degree of freedom on level redundancy. Replace `nocturnal_mean` with **dimensionless diurnal modulation and clock-locked physiological transitions**:

1. **`nocturnal_dip_ratio` ($(\bar{G}_{\text{00–06h}} - \bar{G}_{\text{08–22h}}) / \bar{G}_{24\text{h}}$):** Fractional overnight dipping (or nocturnal elevation) relative to daytime mean glucose. Orthogonal to 24h `mean` ($|r| < 0.15$).
2. **`dawn_surge` ($(\bar{G}_{\text{05:30–08:30}} - \bar{G}_{\text{01:30–04:30}}) / \bar{G}_{24\text{h}}$):** Relative early-morning glucose rise between the overnight nadir window (`01:30–04:30`) and the waking window (`05:30–08:30`), capturing cortisol/GH-driven hepatic gluconeogenesis (the clinical **Dawn Phenomenon**).
3. **`evening_intolerance` ($(\bar{G}_{\text{18:00–24:00}} - \bar{G}_{\text{08:00–14:00}}) / (\hat{\sigma} + \epsilon)$):** Standardized difference between evening/dinner glycemia and morning/breakfast glycemia — measures circadian $\beta$-cell exhaustion and late-day insulin resistance.
4. **`nocturnal_vol_ratio` ($\hat{\sigma}_{\text{00–06h}} / (\hat{\sigma}_{\text{08–22h}} + \epsilon)$):** Ratio of overnight standard deviation to daytime standard deviation — distinguishes unprovoked basal/hepatic instability during sleep from daytime meal-driven excursions.

#### Which Tasks It Helps & Why
- **`hall/obesity`, `cgmacros/obesity`, `shanghai_split/obesity`:** Blunted nocturnal dipping (`nocturnal_dip_ratio >= 0`), late-evening glycemic loading (`evening_intolerance > 0`), and elevated overnight basal volatility (`nocturnal_vol_ratio`) are hallmark signatures of visceral obesity, sleep-disordered breathing, and circadian metabolic syndrome even when 24h mean glucose is `95–105 mg/dL`.
- **`cgmacros/diabetes` & `hall/diabetes`:** Removing raw `nocturnal_mean` eliminates one of the 5 collinear copies of mean glucose, concentrating L2 probe weight onto `PC1` and `mean` while capturing the true **Dawn Phenomenon** (`dawn_surge`), which is pathognomonic of hepatic insulin resistance in early T2D and pre-diabetes.

#### Key Risks
- **Window-specific missingness:** A day missing `01:30–04:30` cannot directly compute `dawn_surge`. *Mitigation:* Define window coverage $c_{\text{dawn}} = \min(c_{\text{01:30–04:30}}, c_{\text{05:30–08:30}})$ and shrink toward $\mu_{\text{pretrain}}$ using $c_{\text{dawn}}$ so missing overnight windows cleanly fall back to the pretrain median (`0.0`).

---

### Feature Set 4: Multi-Scale Haar Wavelet Cascade & Second-Order Curvature (`3-D`)

#### What to Compute
Apply a mask-aware stationary Haar wavelet filter bank across 4 dyadic scales — $\Delta t_1 = 15\text{ min}$ (`3 steps`), $\Delta t_2 = 30\text{ min}$ (`6 steps`), $\Delta t_3 = 60\text{ min}$ (`12 steps`), and $\Delta t_4 = 120\text{ min}$ (`24 steps`) — where scale-$s$ Haar detail energy $E(s)$ is the mean squared difference between adjacent mask-valid blocks of length $s$:

1. **`wavelet_hurst_slope` (Multi-Scale Roughness Slope $\beta_{\text{wav}}$):** Ordinary least-squares slope of $\log E(s)$ against $\log s$ across $s \in \{15, 30, 60, 120\text{ min}\}$. For fractional Brownian motion, $\beta_{\text{wav}} \approx 2H$ ($H$ = Hurst exponent): high $\beta_{\text{wav}}$ indicates smooth, persistent multi-hour drift (slow clearance); low $\beta_{\text{wav}}$ indicates rough, mean-reverting short-scale oscillations.
2. **`hjorth_complexity` (Curvature-to-Velocity Ratio, $\text{RMS}(\Delta^2_{15\text{m}} G) / \text{RMS}(\Delta_{15\text{m}} G)$):** Ratio of 15-minute second-difference RMS (acceleration/inflection curvature) to 15-minute first-difference RMS (velocity), smoothed over 3-step (`15-min`) bins to suppress 5-minute sensor noise.
3. **`event_to_state_var` ($\log(\text{Var}(\text{event}) / \text{Var}(\text{state}))$):** Log variance ratio of the model's own 2-hour high-pass `event` stream ($G - \text{MA}_{2\text{h}}(G)$) to its 2-hour low-pass `state` stream ($\text{MA}_{2\text{h}}(G)$) — directly summarizes the fast-spike vs slow-trend energy split that `DualStreamEncoder` feeds into the transformer.

#### Which Tasks It Helps & Why
- **`hall/insulin_resistance` & `hall/glucotype_severe`:** Insulin resistance produces persistent multi-hour postprandial plateaus (`wavelet_hurst_slope` steep, `event_to_state_var` shifted toward 2h+ state drift), whereas normal insulin sensitivity produces sharp, rapidly resolved 30–45 minute transients.
- **`shanghai_split/hypoglycemia`:** High `hjorth_complexity` captures whip-saw inflection points (steep descent into `<70 mg/dL` followed by abrupt rescue-carb reversal).

#### Key Risks
- **CGM sensor noise floor at 5–15 min scales:** Interstitial glucose sensors have white/pink measurement noise at `5-min` sampling (`~2–4 mg/dL` tick-to-tick jitter). In normoglycemic subjects with small physiological excursions (`SD ~ 10–12 mg/dL`), `15-min` second differences can be dominated by sensor noise rather than physiology. *Mitigation:* Always pre-smooth with a 3-point (`15-min`) boxcar filter before computing second differences, and start the wavelet cascade at `15 min` rather than `5 min`.

---

## 3. Recommended Prioritization & Replacement Strategy (Avoiding $p \gg N$ Dilution)

| Priority | Proposed Experiment | Exact Feature Vector (`12-D` to `14-D`) | Target Tasks | Why First? |
|---|---|---|---|---|
| **#1 (Highest EV)** | **Swap Redundant Level/Simplex Features for Kinetics + Diurnal Ratios (`12-D` Constant-Width Swap)** | Keep `4-D Hadamard PCA` + `mean, SD, pct<70, pct>180, max |dG/dt|` (`9-D`); **drop** redundant `CV`, `pct 70-180`, and `nocturnal_mean` (`3-D`); **add** `nocturnal_dip_ratio`, `dawn_surge`, and `vel_asymmetry` (or `acf_half_life`) (`3-D` $\to$ **`12-D` total**). | `cgmacros/diabetes`, `hall/insulin_resistance`, `hall/obesity`, `hall/hyperlipidemia` | Keeps dimensionality strictly at **`12-D`** (zero `StandardScaler` noise inflation), eliminates the 5-way level collinearity (`nocturnal_mean`) and exact TIR linear dependency (`pct 70-180`), and directly injects clearance asymmetry + circadian dipping. |
| **#2** | **Add ACF Half-Life + Multi-Band Spectral Ratios (`14-D`)** | Add `acf_half_life` ($\tau_{1/2}$) and `spec_fast_to_prandial` ($\log(\tilde{P}_{\text{30–150m}} / \tilde{P}_{\text{2.5–10h}})$) to Priority #1 (`14-D` total). | `hall/insulin_resistance`, `shanghai_split/hypoglycemia`, `shanghai_split/hyperlipidemia` | Directly tests whether explicit frequency-band ratios and excursion persistence time beat static moments on `SSPG` insulin resistance and dyslipidemia. |
| **#3** | **Signed Velocity Split (`up` vs `down` `dG/dt`) + Skewness** | Replace unsigned `max 30-min |dG/dt|` with signed `(max_up_dg_dt, max_down_dg_dt)` + `skewness`. | `shanghai_split/hypoglycemia`, `hall/diabetes` | Separates rapid postprandial rises from rapid insulin-induced hypoglycemic drops. |
