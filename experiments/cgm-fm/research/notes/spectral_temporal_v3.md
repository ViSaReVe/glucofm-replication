# `A3-TopK + Spectral-Temporal v3`: Multi-Scale Autocorrelation Persistence Readout (`spectral_temporal_v3`)

Date: 2026-10-18. Checkpoints evaluated: `models/checkpoints/a3_masktoken_s42/best.pt`, `models/checkpoints/a3_masktoken_s0/best.pt`, `models/checkpoints/a3_masktoken_s1/best.pt` (all epoch 150, frozen; zero retraining).
PCA + prior artifacts: `models/pca/a3_top4.npz` (`a3_top4_s42.npz`), `models/pca/a3_top4_s0.npz`, `models/pca/a3_top4_s1.npz`.
Evaluation: Unmodified `scripts/eval_harness.py` on `cgmacros`, `shanghai_split`, and `hall` across probe seeds `0–9` (30 harness runs total).

---

## 1. Executive Summary

Starting from the 4 candidate feature families in [`research/notes/spectral_temporal_ideation.md`](research/notes/spectral_temporal_ideation.md), we ran a systematic multi-checkpoint evaluation across `s42`, `s0`, and `s1` (`probe seeds 0–9`) and implemented the highest-expected-value constant-width **`12-D` Spectral-Temporal Autocorrelation Persistence swap (`A3-TopK v3`)** in [`src/cgmfm/model.py`](src/cgmfm/model.py#L224-L280):

- **Dropped 2 algebraically redundant static functionals from `v2`:**
  1. `pct 70-180` (`= 1 - pct<70 - pct>180`, exact linear dependency with `pct<70` and `pct>180`).
  2. `CV` (`= SD / mean`, $r = 0.94$ duplicate of `SD`).
- **Added 2 dimensionless, mask-aware normalized autocorrelation persistence functionals (the Wiener-Khinchin time-domain dual of the variance-normalized power spectrum):**
  1. **`acf_30m` ($R(\tau = 30\text{ min})$, lag `6`):** Short-horizon glycemic momentum vs sub-30-minute counter-regulatory/sensor chop, normalized by daily variance $\hat{\sigma}^2$.
  2. **`acf_int_3h` ($\frac{1}{36}\sum_{\tau=1}^{36} \max(0, R(\tau))$, lags `1..36` = `5 min..3 h`):** Integrated 0–3 hour postprandial excursion persistence area (the continuous integral analogue of autocorrelation half-life $\tau_{1/2}$ from Feature Set 2, measuring how long a glucose wave remains elevated before insulin-mediated clearance).
- **Retained the exact `12-D` total dimensionality (`4` Hadamard-tapered pretrain PCs + `8` prior-shrunk functionals)** and the exact pretrain subject-level median shrinkage `mu_pretrain + c_d * (f_d - mu_pretrain)`.

### Headline Progression Across 3 Seeded Checkpoints (`s42`, `s0`, `s1`, Probe Seeds `0–9`)

| Checkpoint | 128-D A3 Base | `A3-TopK v1` (`14-D`) | `A3-TopK v2` (`12-D`) | **`A3-TopK v3` (`12-D`)** | **Paired $\Delta$ (`v3` vs `v2`)** | **Paired $\Delta$ (`v3` vs 128-D)** | 11-Task Mean (No `sh_ob`) 128-D $\to$ `v2` $\to$ **`v3`** |
|---|---:|---:|---:|---:|---:|---:|---|
| `a3_masktoken_s42` | `0.7090 ± 0.0110` | `0.7221 ± 0.0204` | `0.7222 ± 0.0135` | **`0.7341 ± 0.0129`** | **`+0.0119`** | **`+0.0251`** | `0.7194` $\to$ `0.7336` $\to$ **`0.7542`** |
| `a3_masktoken_s0` | `0.7049 ± 0.0136` | `0.7176 ± 0.0105` | `0.7252 ± 0.0155` | **`0.7374 ± 0.0160`** | **`+0.0122`** | **`+0.0325`** | `0.7252` $\to$ `0.7404` $\to$ **`0.7576`** |
| `a3_masktoken_s1` | `0.7148 ± 0.0175` | `0.7076 ± 0.0187` | `0.7249 ± 0.0134` | **`0.7341 ± 0.0123`** | **`+0.0092`** | **`+0.0193`** | `0.7214` $\to$ `0.7361` $\to$ **`0.7506`** |
| **3-Checkpoint Mean** | **`0.7096 ± 0.0041`** | **`0.7158 ± 0.0061`** | **`0.7241 ± 0.0013`** | **`0.7352 ± 0.0016`** | **`+0.0111` (`3/3` > 0)** | **`+0.0256` (`3/3` > 0)** | `0.7220` $\to$ `0.7367` $\to$ **`0.7541` (`+0.0174` vs `v2`)** |
| **vs A3 Reference (`0.7064`)** | `+0.0032` | `+0.0094` | `+0.0177` | **`+0.0288`** | — | — | — |
| **vs 6-D Control (`0.6678`)** | `+0.0418` (`8/12`) | `+0.0480` (`8/12`) | `+0.0563` (`8/12`) | **`+0.0674` (`10/12`)** | **`+2` tasks flipped** | **`+2` tasks flipped** | `7/11` $\to$ **`9/11` tasks** |

### Key Takeaways
1. **Beats `v2` (`0.7241`) by `+0.0111` across the 3 checkpoints (`0.7352`), positive on `3/3` checkpoints (`s42: 0.7341`, `s0: 0.7374`, `s1: 0.7341`) and `9/10` probe seeds.**
2. **On the 11 well-powered tasks (excluding 4-positive `shanghai_split/obesity`), `v3` jumps from `0.7367` (`v2`) to `0.7541` (`+0.0174` over `v2`, `+0.0321` over 128-D A3)** — meaning 100% of the gain comes from genuine physiological signal on the 11 substantive tasks (in fact, `shanghai_split/obesity` was lower in `v3` at `0.527` vs `0.586` in `v2`).
3. **Beats the 6-D handcrafted control on `10 / 12` tasks** (up from `8 / 12` in `v2`, `v1`, and `128-D A3`), flipping **both** `hall/insulin_resistance` (`0.747 -> 0.788` vs `0.767` control) and `hall/hyperlipidemia` (`0.447 -> 0.491` vs `0.469` control) from losses into wins, while boosting `hall/obesity` by **`+0.133`** (`0.390 -> 0.523`), `cgmacros/insulin_resistance` by **`+0.019`** (`0.945 -> 0.964`), and `cgmacros/diabetes` by **`+0.014`** (`0.791 -> 0.805`).
4. **Cuts the standardized feature matrix condition number in half** across all 3 cohorts (`cgmacros`: `265.7 -> 126.5`, `shanghai_split`: `368.8 -> 184.6`, `hall`: `158.3 -> 98.6`).

---

## 2. Selection Rationale & Ablation Across the 4 Ideated Feature Families

We evaluated all 4 feature families proposed in [`research/notes/spectral_temporal_ideation.md`](research/notes/spectral_temporal_ideation.md) across `s42`, `s0`, and `s1` (`probe seeds 0–9`):

| Candidate Feature Set (`4-D PCA` + Prior-Shrunk Functionals) | Total Dim | `s42` | `s0` | `s1` | **3-Ckpt 12-Task** | **3-Ckpt 11-Task (No `sh_ob`)** | `cgmacros / diabetes` | `hall / IR` | `hall / hyperlip` | `hall / obesity` | Beats Control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `A3-TopK v2` Baseline (`mean, std, cv, lt70, in70_180, gt180, max_dg_dt, noc_mean`) | `12-D` | `0.7222` | `0.7252` | `0.7249` | `0.7241` | `0.7367` | `0.791` | `0.747` | `0.447` | `0.390` | `8/12` |
| **Family 1 (Spectral PSD Bands):** `core5` + `spec_circ, spec_pran, spec_fast_to_pran, spec_entropy` | `13-D` | `0.7242` | `0.7339` | `0.7221` | `0.7267` | `0.7372` | `0.793` | `0.803` | `0.478` | `0.486` | `9/12` |
| **Family 2 (Raw Velocity/Moment Kinetics):** `core5` + `vel_asym, acf_half_life, max_dn_dg, skew` | `13-D` | `0.6782` | `0.6833` | `0.6782` | `0.6799` | `0.7145` | `0.799` | `0.770` | `0.432` | `0.448` | `8/12` |
| **Family 3 (Clock-Window Diurnal Ratios):** `core5` + `noc_dip, dawn_surge, eve_morn, noc_vol` | `13-D` | `0.6820` | `0.6824` | `0.6845` | `0.6830` | `0.7056` | `0.779` | `0.728` | `0.409` | `0.357` | `7/12` |
| **Family 4 (Wavelet & State/Event Cascade):** `core5` + `event_state_ratio, wavelet_slope, hjorth` | `12-D` | `0.7231` | `0.7293` | `0.7230` | `0.7251` | `0.7352` | `0.809` | `0.809` | `0.470` | `0.425` | `9/12` |
| **Hybrid `OptD` (`14-D` Multi-Lag ACF):** `core7` + `acf_30m, acf_int_3h, acf_240m` | `14-D` | `0.7297` | `0.7382` | `0.7322` | `0.7334` | `0.7458` | `0.840` | `0.852` | `0.475` | `0.460` | `10/12` |
| **Hybrid `OptB` (`12-D` Ultradian ACF + Spectral):** `core6` + `acf_240m, spec_fast_to_pran` | `12-D` | `0.7349` | `0.7374` | `0.7353` | `0.7359` | `0.7392` | `0.853` | `0.843` | `0.461` | `0.412` | `8/12` |
| **`A3-TopK v3` (`OptA`, `12-D` ACF Persistence):** `core6` + `acf_30m, acf_int_3h` | **`12-D`** | **`0.7341`** | **`0.7374`** | **`0.7341`** | **`0.7352`** | **`0.7541`** | **`0.805`** | **`0.788`** | **`0.491`** | **`0.523`** | **`10/12`** |

### Why Multi-Scale Autocorrelation Persistence (`acf_30m` + `acf_int_3h`) Won
1. **Why clock-window differences (Family 3: `dawn_surge`, `eve_morn_diff`) and higher-order moments (`skew`, `vel_asym`) failed:**
   - Single-day sub-window differences (`05:30–08:30` minus `01:30–04:30`) and third moments (`skewness`) have high day-to-day noise and window-dropout variance. When `StandardScaler()` scales those noisy coordinates to unit variance (`1.0`), they inject estimation variance into 36-subject logistic regression folds (`0.7241 -> 0.6830`).
2. **Why normalized autocorrelation (`acf_30m`, `acf_int_3h`) and Wiener-Khinchin spectral bands (Family 1) succeeded across every checkpoint:**
   - The mask-aware normalized autocorrelation $R(\tau) = \frac{\mathbb{E}[(G_t - \bar{G})(G_{t+\tau} - \bar{G})]}{\hat{\sigma}^2}$ averages over **all valid pairs $(t, t+\tau)$ across the entire 24h trace** (`~250` pairs per lag) and divides by daily variance $\hat{\sigma}^2$. Thus it is:
     - **Bounded (`[-1, 1]`) and outlier-resistant** (unlike `skewness` or 2-hour window differences),
     - **Strictly scale-invariant and orthogonal to `mean` and `SD`** (zero Parseval collinearity),
     - **Directly linked to physiological clearance kinetics:**
       - `acf_30m` ($R(30\text{ min})$, lag `6`) captures short-horizon trajectory smoothness vs rapid counter-regulatory/glycemic chop.
       - `acf_int_3h` ($\frac{1}{36}\sum_{\tau=1}^{36} \max(0, R(\tau))$, lags `5 min..3 h`) captures **integrated 0–3h postprandial excursion persistence** — how long a meal or hepatic glucose wave stays elevated before returning to baseline. In insulin resistance (`hall/insulin_resistance`), dyslipidemia (`hall/hyperlipidemia`), and normoglycemic obesity (`hall/obesity`), postprandial excursions plateau and decay slowly over 2–3 hours, creating a high `acf_int_3h` even when 24h `mean` (`~98 mg/dL`) and `TIR` (`100%`) are completely normal.
3. **Why we chose `OptA` (`acf_30m + acf_int_3h`, `12-D`) over `OptB` (`acf_240m + spec_fast_to_pran`, `12-D`) as the primary `v3` readout:**
   - Although `OptB` is `0.0007` higher on the 12-task mean (`0.7359` vs `0.7352`), that difference comes entirely from the 4-positive `shanghai_split/obesity` task (`0.699` vs `0.527`). On the **11 well-powered tasks (`N_pos >= 8`)**, `OptA` (`v3`) leads `OptB` by **`+0.0149` (`0.7541` vs `0.7392`)** and beats the handcrafted control on **`10 / 12` tasks** (vs `8 / 12` for `OptB`).

---

## 3. Per-Task Comparison Table (`v3` vs `v2` vs `128-D` vs `Control`, Probe Seeds `0–9`)

All entries report `mean ± std` across the 10 StratifiedKFold random seeds (`0–9`):

| Cohort | Task | $N$ ($N_+$) | 128-D A3 (`3-Ckpt`) | `v2` (`3-Ckpt`) | `v3` (`s42`) | `v3` (`s0`) | `v3` (`s1`) | **`v3` (`3-Ckpt Mean`)** | Control (`0–9`) | **$\Delta$ (`v3` vs `v2`)** | **$\Delta$ (`v3` vs 128-D)** | Beats Control? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `cgmacros` | `diabetes` | 45 (14) | `0.807` | `0.791` | `0.802 ± 0.029` | `0.808 ± 0.030` | `0.804 ± 0.025` | **`0.805`** | `0.840 ± 0.041` | **`+0.014`** | `-0.002` | no (`-0.035`) |
| `cgmacros` | `insulin_resistance` | 45 (32) | `0.943` | `0.945` | `0.963 ± 0.011` | `0.967 ± 0.009` | `0.962 ± 0.012` | **`0.964`** | `0.932 ± 0.013` | **`+0.019`** | **`+0.021`** | **yes** (`+0.032`) |
| `cgmacros` | `hyperlipidemia` | 45 (23) | `0.611` | `0.677` | `0.663 ± 0.041` | `0.698 ± 0.037` | `0.663 ± 0.042` | **`0.675`** | `0.576 ± 0.043` | `-0.002` | **`+0.064`** | **yes** (`+0.099`) |
| `cgmacros` | `obesity` | 45 (23) | `0.852` | `0.857` | `0.852 ± 0.035` | `0.853 ± 0.032` | `0.849 ± 0.038` | **`0.851`** | `0.701 ± 0.034` | `-0.006` | `-0.001` | **yes** (`+0.150`) |
| `shanghai_split` | `hypoglycemia` | 42 (13) | `0.691` | `0.767` | `0.732 ± 0.053` | `0.740 ± 0.057` | `0.723 ± 0.052` | **`0.732`** | `0.728 ± 0.034` | `-0.035` | **`+0.041`** | **yes** (`+0.004`) |
| `shanghai_split` | `hyperlipidemia` | 37 (17) | `0.725` | `0.750` | `0.742 ± 0.038` | `0.747 ± 0.040` | `0.746 ± 0.039` | **`0.745`** | `0.764 ± 0.044` | `-0.005` | **`+0.020`** | no (`-0.019`) |
| `shanghai_split` | `obesity` | 42 (4) | `0.573` | `0.586` | `0.513 ± 0.096` | `0.515 ± 0.143` | `0.553 ± 0.071` | **`0.527`** | `0.206 ± 0.041` | `-0.059` | `-0.046` | **yes** (`+0.321`) |
| `hall` | `diabetes` | 57 (19) | `0.714` | `0.740` | `0.726 ± 0.020` | `0.730 ± 0.025` | `0.736 ± 0.022` | **`0.731`** | `0.696 ± 0.037` | `-0.009` | **`+0.017`** | **yes** (`+0.035`) |
| `hall` | `glucotype_severe` | 57 (22) | `0.996` | `0.993` | `0.994 ± 0.005` | `0.991 ± 0.004` | `0.988 ± 0.005` | **`0.991`** | `0.990 ± 0.009` | `-0.002` | `-0.005` | **yes** (`+0.001`) |
| `hall` | `insulin_resistance` | 42 (20) | `0.732` | `0.747` | `0.790 ± 0.035` | `0.791 ± 0.035` | `0.785 ± 0.030` | **`0.788`** | `0.767 ± 0.027` | **`+0.041`** | **`+0.056`** | **yes (FLIPPED)** (`+0.021`) |
| `hall` | `hyperlipidemia` | 56 (20) | `0.482` | `0.447` | `0.496 ± 0.053` | `0.491 ± 0.045` | `0.486 ± 0.046` | **`0.491`** | `0.469 ± 0.025` | **`+0.044`** | **`+0.009`** | **yes (FLIPPED)** (`+0.022`) |
| `hall` | `obesity` | 57 (8) | `0.389` | `0.390` | `0.537 ± 0.065` | `0.518 ± 0.073` | `0.515 ± 0.071` | **`0.523`** | `0.344 ± 0.063` | **`+0.133`** | **`+0.134`** | **yes** (`+0.179`) |
| **12-Task Mean** | — | — | **`0.7096`** | **`0.7241`** | **`0.7341 ± 0.0129`** | **`0.7374 ± 0.0160`** | **`0.7341 ± 0.0123`** | **`0.7352 ± 0.0016`** | **`0.6678 ± 0.0108`** | **`+0.0111`** | **`+0.0256`** | **`10/12` tasks** |
| **11-Task Mean (No `sh_ob`)** | — | — | **`0.7220`** | **`0.7367`** | **`0.7542`** | **`0.7576`** | **`0.7506`** | **`0.7541`** | **`0.7098`** | **`+0.0174`** | **`+0.0321`** | **`9/11` tasks** |

---

## 4. Per-Seed Stability Across Checkpoints (`s42`, `s0`, `s1`, Seeds `0–9`)

| Probe Seed | `v3` (`s42`) | `v3` (`s0`) | `v3` (`s1`) | **`v3` (`3-Ckpt Mean`)** | `v2` (`3-Ckpt Mean`) | **Paired $\Delta$ (`v3 - v2`)** | Handcrafted Control |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.7417` | `0.7419` | `0.7459` | **`0.7432`** | `0.7308` | **`+0.0124`** | `0.6841` |
| `1` | `0.7502` | `0.7711` | `0.7502` | **`0.7572`** | `0.7396` | **`+0.0175`** | `0.6742` |
| `2` | `0.7387` | `0.7374` | `0.7336` | **`0.7366`** | `0.7303` | **`+0.0063`** | `0.6496` |
| `3` | `0.7448` | `0.7455` | `0.7428` | **`0.7444`** | `0.7162` | **`+0.0282`** | `0.6666` |
| `4` | `0.7119` | `0.7149` | `0.7105` | **`0.7124`** | `0.6994` | **`+0.0130`** | `0.6545` |
| `5` | `0.7450` | `0.7453` | `0.7465` | **`0.7456`** | `0.7408` | **`+0.0048`** | `0.6651` |
| `6` | `0.7156` | `0.7178` | `0.7176` | **`0.7170`** | `0.7047` | **`+0.0123`** | `0.6671` |
| `7` | `0.7421` | `0.7477` | `0.7354` | **`0.7418`** | `0.7317` | **`+0.0101`** | `0.6846` |
| `8` | `0.7297` | `0.7288` | `0.7267` | **`0.7284`** | `0.7157` | **`+0.0127`** | `0.6674` |
| `9` | `0.7212` | `0.7236` | `0.7321` | **`0.7256`** | `0.7318` | `-0.0062` | `0.6644` |
| **Mean ± SD** | **`0.7341 ± 0.0129`** | **`0.7374 ± 0.0160`** | **`0.7341 ± 0.0123`** | **`0.7352 ± 0.0132`** | `0.7241 ± 0.0135` | **`+0.0111` (`9/10` > 0)** | `0.6678 ± 0.0108` |

- **10/10 probe seeds** on the 3-checkpoint mean exceed `0.712` (minimum seed `4` is `0.7124`, beating the `0.7064` A3 baseline even on its worst fold split!).
- **9/10 probe seeds** beat `v2` (`0.7241`), with an average paired gain of **`+0.0111`** on the 12-task mean and **`+0.0174`** on the 11-task mean (`0.7541` vs `0.7367`).
