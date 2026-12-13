# Phase 3: Conceptual Innovation Directions for CGM Representation Learning

> **Context:** See [field_understanding.md](research/notes/field_understanding.md) for the Phase 1–2 deep analysis of **GlucoFM** (`arXiv:2605.30865v2`), **TER** (`arXiv:2609.28199v2`), **X-CGM-JEPA** (`arXiv:2605.00933v1`), **Varela et al.** (`PMC3052716`, `PMC6919578`), and **Crenier et al.** (*JCEM* 2016).

---

## Executive Diagnostic: Before Proposing Solutions, Ask Three Questions

### 1. What physiological mechanism is *no* paper modeling?
Every existing paper treats a CGM trace $G(t)$ as a **self-contained autonomous signal** and summarizes its surface morphology (excursion height, area, standard deviation, KDE density, or patch transition). None of them model the **input–output system identification** problem at the heart of metabolic physiology:
$$\underbrace{G(t) - G_{\text{basal}}(t)}_{\text{Observed CGM}} \;=\; \int_0^t \underbrace{h_s(\tau)}_{\substack{\text{Intrinsic Patient}\\\text{Impulse Response}}} \cdot \underbrace{u_{s,d}(t - \tau)}_{\substack{\text{Unobserved Behavioral}\\\text{Meal/Stress Forcing}}} \, d\tau$$
When an unlogged normoglycemic subject eats a large high-glycemic meal, their excursion peak and area match those of a pre-diabetic subject eating a modest meal. Because GlucoFM, TER, and X-CGM-JEPA do not deconvolve the **intrinsic clearance operator $h_s(\tau)$** from the **extrinsic behavioral forcing $u_{s,d}(t)$**, they systematically confound diet with disease—which is why TER's fixed $\ge 30\text{ mg/dL}$ excursion detector loses **$-0.9\text{ pp}$** on Insulin Resistance and **$-4.5\text{ pp}$** on $\beta$-cell dysfunction against GlucoFM.

### 2. What would a clinician or physiologist say is missing?
A clinical endocrinologist interpreting an OGTT, IVGTT, or ambulatory AGP looks for **three regime-specific signatures** that current foundation models blur together:
1. **First-Phase Secretory Braking (0–45 min post-initiation):** How rapidly does the second derivative $\ddot{G}(t)$ turn negative after a glycemic rise begins? Loss of first-phase $\beta$-cell insulin release delays this inflection point ($\tau_{\text{infl}} \uparrow$) long before fasting glucose or HbA1c rises.
2. **Fractional Post-Peak Clearance Rate (60–180 min post-peak):** Once the meal absorption wave crests, glucose decay in a linear homeostatic regime follows $\dot{G}(t) \approx -k_{\text{disp}} \cdot (G(t) - G_{\text{basal}}(t))$. Crucially, the **log-clearance rate** $k_{\text{disp}} = -\frac{d}{dt}\ln(G(t) - G_{\text{basal}}(t))$ is **invariant to meal size** in a first-order system! Neither GlucoFM nor TER computes amplitude-normalized decay rates.
3. **Nocturnal Unforced Basal Set-Point vs. Dawn Cortisol/GH Surge (00:00–07:00):** During sleep ($u_{s,d}(t) \equiv 0$), hepatic insulin resistance manifests as an elevated, non-decaying nocturnal plateau and an exaggerated 04:00–07:00 dawn slope, completely unconfounded by meals.

### 3. If we had to bet on *one* idea that changes the field, what is it?
**Direction 3 below (`Physio-TER`: Episodic Cross-Person Mechanistic Transfer + Deconvolved Multi-Scale Operators).**
TER proved that the biggest bottleneck in CGM foundation models is not encoder capacity, but **within-person nuisance overfitting**: training the representation via an identity-disjoint, differentiable Ridge transfer objective (`fit on subject group F, score on disjoint group T`) yields **+7.69 pp PR-AUC** by killing features that do not share a consistent linear meaning across people. Meanwhile, Varela, Crenier, and our `A3-TopK v3` (`0.7352` PR-AUC) proved that **multi-scale autocorrelation decay and mechanistic homeostatic operators** carry the non-glycemic insulin resistance and $\beta$-cell signals that TER's heuristic 336-target bank misses. Combining **deconvolved multi-scale physiological operators** with **episodic cross-person Ridge pretraining** unites both breakthroughs in a single framework.

---

## Direction 1: Blind Deconvolution of the Glucoregulatory Green's Function (`Deconv-SysID`)

### Core Insight
Observed CGM excursions confound unknown behavioral inputs (meal size, timing, glycemic index) with intrinsic metabolic physiology (insulin sensitivity $S_I$ and $\beta$-cell responsiveness $\Phi$). By formulating CGM representation learning as **sparse blind system identification**—decomposing each 24h trace into a circadian hepatic baseline $G_{\text{basal}}(t)$, a sparse non-negative meal impulse train $u_{s,d}(t) \ge 0$, and a **subject-invariant causal Green's function (impulse response kernel) $h_s(\tau)$**—we can characterize a patient's metabolic state by their **intrinsic transfer function** rather than their diet.

### Why It Is Novel (What Existing Papers Miss)
* **GlucoFM** (`arXiv:2605.30865`) applies a *universal* causal Gaussian filter ($\sigma \approx 10\text{–}60\text{ min}$) to separate slow state $S$ and fast event $E$, and learns hour-to-hour patch transitions. Both $S_i$ and $E_i$ remain linearly proportional to meal size $u(t)$.
* **TER** (`arXiv:2609.28199`) defines meal excursions via a hard threshold ($\ge 30\text{ mg/dL}$ rise within 2h) and summarizes their raw peak, area, and duration. In normoglycemic insulin resistance (e.g., Shanghai IR or Hall obesity), excursions often peak only $15\text{–}25\text{ mg/dL}$ above baseline—falling completely below TER's detector threshold—yet exhibit severely prolonged clearance tails.
* **X-CGM-JEPA** (`arXiv:2605.00933`) computes a 2D KDE over $(G, \dot{G}, \ddot{G})$, which mixes all hours of the day and scales derivatives linearly with meal amplitude.
* **Classical Bergman Minimal Model** requires known IV/oral glucose inputs and blood insulin assays. No existing CGM foundation model performs **unsupervised blind deconvolution** across multi-day free-living CGM to isolate amplitude-invariant clearance kinetics.

### Mathematical & Physiological Formulation
Linearizing the Bergman minimal model around a subject's circadian hepatic baseline $G_{\text{basal}}(t)$ yields a damped second-order linear time-invariant (LTI) system driven by gut glucose appearance $u_{s,d}(t) \ge 0$:
$$\ddot{g}(t) + 2\zeta_s \omega_{0,s} \dot{g}(t) + \omega_{0,s}^2 g(t) \;=\; u_{s,d}(t), \qquad g(t) \triangleq G(t) - G_{\text{basal}}(t)$$
where the **effective damping rate** $2\zeta_s \omega_{0,s} = p_1 + p_3 + S_I X_0$ reflects hepatic + peripheral insulin sensitivity, and the **natural restoring frequency** $\omega_{0,s}^2 = p_3 S_I \Phi_{\text{total}}$ reflects coupled $\beta$-cell secretory gain $\times$ insulin action:
1. **Healthy metabolism ($\zeta_s < 1$, high $\omega_{0,s}$):** Underdamped/critically damped response—rapid braking (early inflection $\tau_{\text{infl}}$), fast exponential clearance ($k_{\text{disp}} \uparrow$), and a slight post-absorptive dip below baseline before settling.
2. **Insulin resistance ($S_I \downarrow$, compensatory $\Phi \uparrow$):** Damping rate drops and late insulin persists—prolonged plateau, slow fractional decay $k_{\text{disp}} \downarrow$, and high 2–3h tail area ratio.
3. **$\beta$-cell dysfunction ($\Phi_{\text{dynamic}} \downarrow$):** Delayed first-phase braking—long inflection lag $\tau_{\text{infl}} \uparrow$ and steep initial rise-to-braking ratio, diverging in the 110–165 min post-load window (matching X-CGM-JEPA's P2 finding).

Even without iterative optimization at inference time, we can extract **four exact meal-amplitude-invariant system-ID functionals** directly from masked 5-minute traces:
1. **Amplitude-Normalized Fractional Clearance Rate ($k_{\text{disp}}$):**
   Evaluated selectively on **autonomous clearance segments** $\mathcal{C} = \{t : g(t) > \epsilon,\; \dot{g}(t) < 0,\; \ddot{g}(t) \ge 0\}$ (where gut absorption has ended and glucose is decaying toward baseline):
   $$k_{\text{disp}} \;=\; \operatorname{median}_{t \in \mathcal{C}} \left( -\frac{\dot{g}(t)}{g(t) + \epsilon_0} \right)$$
   Because $g(t) = A e^{-k_{\text{disp}} t}$ gives $-\dot{g}(t)/g(t) = k_{\text{disp}}$, the unknown meal amplitude $A$ **cancels out analytically**.
2. **First-Phase Braking Latency ($\tau_{\text{brake}}$ / Curvature Gain):**
   The ratio of negative restoring acceleration to positive upward velocity during rising segments $\mathcal{R} = \{t : \dot{g}(t) > 0\}$:
   $$\kappa_{\text{brake}} \;=\; \frac{\sum_{t \in \mathcal{R}} \max(-\ddot{g}(t), 0) \cdot \dot{g}(t)}{\sum_{t \in \mathcal{R}} \dot{g}(t)^2 + \epsilon_0}$$
   Measures how aggressively endogenous insulin decelerates a rising glucose wave per unit upward velocity—again **scale-invariant** to excursion amplitude.
3. **Unforced Nocturnal Hepatic Drift ($\mu_{\text{noct}}, \beta_{\text{dawn}}$):**
   During the 01:00–05:00 unforced window, $u(t) \approx 0$, isolating basal hepatic glucose output ($G_{\text{noct}}$) and the 04:00–07:00 counter-regulatory dawn slope ($\beta_{\text{dawn}}$) cleanly from daytime meals.
4. **Subject-Shared Kernel Consistency (Pretraining Auxiliary):**
   Across multiple days $d \in \{1,\dots,D\}$ of the same subject $s$, the meal impulses $u_{s,d}(t)$ change daily, while the bi-exponential Green's function $h_s(\tau; \theta_s) = \frac{1}{\tau_1 - \tau_2}(e^{-\tau/\tau_1} - e^{-\tau/\tau_2})\mathbb{I}[\tau \ge 0]$ is **shared across days** ($\theta_{s,d} \approx \theta_s$) with $\ell_1$ sparsity on $u_{s,d}(t) \ge 0$.

```
Observed CGM G_{s,d}(t) ──► Subtract Circadian Lower Envelope G_basal(t)
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
      Subject-Invariant Kernel h_s(τ)        Daily Sparse Forcing u_{s,d}(t) ≥ 0
   (k_disp, κ_brake, τ_peak, ζ_damping)        (Meal timing & size nuisance;
    ──► Retained in Disease Readout             discarded for diagnosis)
```

### How to Test It
1. **Zero-Training Closed-Form Diagnostic Test (Immediate, <10 minutes):**
   Implement the mask-aware amplitude-invariant clearance functionals (`k_disp` on autonomous decay segments, `kappa_brake` on rising segments, `nocturnal_floor_ratio`, and `post_peak_tail_ratio_2h_vs_1h`) inside `src/cgmfm/model.py` (or a standalone evaluation script on the cached benchmark folds).
2. **Confounding Decoupling Check:**
   Compute the correlation of `k_disp` and `kappa_brake` against:
   - Total daily glycemic excursion amplitude (`sd`, `mage`, `q90 - q10`)
   - Ground-truth insulin resistance (`shanghai_ir`, `hall_ir`, `cgmacros_ir`, `uci_ir`) and $\beta$-cell function (`shanghai_betacell`, `hall_betacell`, `cgmacros_betacell`).
3. **Full Benchmark Comparison:**
   Run the 3-checkpoint (`s42`, `s123`, `s456`) 12-task nested CV protocol comparing `A3-TopK v3` (`0.7352`) vs. `A3-TopK + Deconv-SysID` functionals under the exact same prior-shrunk linear readout.

### What Would Prove or Disprove It
* **Proof Criteria:**
  1. `k_disp` and `kappa_brake` show low correlation ($|r| < 0.35$) with raw excursion amplitude (`sd`/`q90`), confirming meal-amplitude invariance.
  2. Significant positive gains ($\ge +1.0\text{ to }+2.0\text{ pp}$ mean PR-AUC) specifically on the **normoglycemic / sub-threshold IR and $\beta$-cell tasks** (`hall_ir`, `hall_betacell`, `shanghai_ir`, `shanghai_betacell`, `uci_ir`, `uci_betacell`) where TER's $\ge 30\text{ mg/dL}$ threshold fails.
  3. Overall 3-checkpoint 12-task PR-AUC improves over `0.7352` (`0.7541` ex-`colitis`) with $\ge 9/12$ task wins.
* **Falsification Criteria:**
  1. If `k_disp` is collinear ($|r| > 0.85$) with `acf_int_3h` or `sd` and adds $\le 0.001$ PR-AUC across the IR/$\beta$-cell task family, then first-order post-peak log-clearance is already fully captured by integrated autocorrelation + scale statistics on 5-minute grids.

---

## Direction 2: Multi-Scale Structure & Time-Reversal Irreversibility Spectrum (`Fractal-Flow`)

### Core Insight
Glucoregulation is a **nonequilibrium, multi-timescale feedback cascade** where different hormones operate at distinct temporal scales ($\tau \in [10\text{ min}, 15\text{ min}]$ neural/first-phase $\beta$-cell; $\tau \in [30\text{ min}, 90\text{ min}]$ hepatic suppression; $\tau \in [1\text{ h}, 4\text{ h}]$ peripheral GLUT4 clearance). Instead of collapsing complexity into a single scalar DFA $\alpha$ (Varela/Crenier) or fixing an arbitrary 1-hour patch boundary (GlucoFM), we should represent a CGM trace by its **continuous multi-scale structure-function spectrum $S_2(\tau)$** and **multi-scale time-reversal asymmetry spectrum $\mathcal{A}(\tau)$** across $\tau \in \{5\text{m}, 15\text{m}, 30\text{m}, 1\text{h}, 2\text{h}, 4\text{h}\}$.

### Why It Is Novel (What Existing Papers Miss)
* **Varela (`PMC3052716`, `PMC6919578`) & Crenier (*JCEM* 2016)** fit a single regression line to $\log F(s)$ vs. $\log s$ across $15\text{ min} \to 24\text{ h}$ to get a scalar $\alpha$. This **erases the crossover scale $s^*$** where short-term positive momentum (meal absorption, $\alpha_{\text{fast}} \approx 1.4\text{–}1.6$) bends into medium-term negative feedback (homeostatic restoration, $\alpha_{\text{slow}} \to 0.8\text{–}1.1$). Worse, standard DFA cannot handle missing data gaps without interpolation artifacts.
* **GlucoFM (`arXiv:2605.30865`)** hard-codes 1-hour patches ($P=12$) and a single Gaussian smoothing scale $\sigma \in [10, 60]\text{ min}$, blinding the model to scaling ratios across timescales.
* **TER (`arXiv:2609.28199`)** includes an odd time-reversal branch $z_{\text{odd}}(x) = \frac{1}{2}[f(x) - f(\text{rev } x)]$ in its neural Stage A encoder, **but its 336 explicit evidence targets contain zero time-reversal or multi-scale fractal targets**—so the odd branch receives no direct supervision for physiological irreversibility!
* **Non-equilibrium statistical physics** proves that a healthy driven-dissipative homeostatic loop breaks time-reversal symmetry strongly at the characteristic timescale of its active controller (fast rise, controlled asymmetric clearance), whereas a degraded controller (insulin resistance / $\beta$-cell failure) becomes more sluggish and symmetric at short lags while accumulating asymmetric drift at long lags.

### Mathematical & Physiological Formulation
For any lag $\tau \in \mathcal{T} = \{1, 2, 3, 6, 12, 24, 36, 48\}$ (in 5-minute steps, i.e., $5\text{ min} \to 4\text{ h}$), define the **exact mask-aware lag-$\tau$ increment** $\Delta_\tau G(t) = G(t + \tau) - G(t)$ over valid observed pairs $\Omega_\tau = \{t : m_t = 1 \text{ and } m_{t+\tau} = 1\}$ (requiring **zero interpolation** across sensor gaps):

1. **Multi-Scale Generalized Structure Function (Gap-Safe Local Hurst Spectrum):**
   $$V(\tau) \;=\; \frac{1}{|\Omega_\tau|} \sum_{t \in \Omega_\tau} \big(\Delta_\tau G(t)\big)^2 \;=\; 2\sigma_G^2 \big(1 - \rho(\tau)\big)$$
   The **local scaling exponent (scale-dependent Hurst/DFA slope)** between timescales $\tau_1 < \tau_2$ is:
   $$H(\tau_1, \tau_2) \;=\; \frac{1}{2} \frac{\ln V(\tau_2) - \ln V(\tau_1)}{\ln \tau_2 - \ln \tau_1}$$
   * **Fast Scaling Slope $H_{\text{fast}} = H(15\text{m}, 45\text{m})$:** Measures short-term smoothness vs. rapid regulatory responsiveness (sensitive to $\beta$-cell first-phase action and Crenier's peripheral eGDR).
   * **Slow Homeostatic Slope $H_{\text{slow}} = H(1\text{h}, 3\text{h})$:** Measures whether excursions are bounded and turned around within 1–3 hours ($H_{\text{slow}} \to 0$ when homeostatic clamping succeeds; $H_{\text{slow}}$ stays high when insulin resistance leaves glucose drifting).
   * **Homeostatic Crossover Curvature ($\Delta H = H_{\text{fast}} - H_{\text{slow}}$):** Measures the strength of the regulatory "bend" (how strongly feedback engages between 30 minutes and 3 hours). In healthy physiology, $\Delta H$ is large and positive; in progressive metabolic syndrome (Varela 2008), the bend flattens ($\Delta H \to 0$) as the feedback loop loses gain.

2. **Multi-Scale Time-Reversal Irreversibility Spectrum ($\mathcal{A}(\tau)$):**
   A stationary Gaussian process is strictly time-reversible ($\Delta_\tau G(t)$ has a symmetric distribution). Active hormonal control introduces **scale-dependent skewness of increments**:
   $$\mathcal{A}(\tau) \;=\; \frac{\frac{1}{|\Omega_\tau|} \sum_{t \in \Omega_\tau} \big(\Delta_\tau G(t)\big)^3}{\Big(\frac{1}{|\Omega_\tau|} \sum_{t \in \Omega_\tau} \big(\Delta_\tau G(t)\big)^2 + \epsilon_0\Big)^{3/2}}$$
   * At $\tau = 30\text{–}60\text{ min}$, gut absorption is faster than clearance ($\mathcal{A}(\tau) > 0$).
   * At $\tau = 90\text{–}180\text{ min}$, delayed hyperinsulinemic clearance in reactive/insulin-resistant states vs. blunted $\beta$-cell response produces distinct sign and magnitude shifts in $\mathcal{A}(\tau)$.
   * Crucially, $\mathcal{A}(\tau)$ is **strictly invariant to both additive shifts ($G + c$) and multiplicative scaling ($\alpha G$)**!

### How to Test It
1. **Compute the Exact Mask-Aware $(H_{\text{fast}}, H_{\text{slow}}, \Delta H, \mathcal{A}_{30\text{m}}, \mathcal{A}_{2\text{h}})$ Spectrum:**
   Because $V(\tau)$ and $\mathcal{A}(\tau)$ use only valid observed pairs $\Omega_\tau$, they run in $O(L)$ vector operations in PyTorch with zero loops and zero interpolation across missing sensor windows.
2. **Test Orthogonality & Physiological Specificity:**
   Evaluate on the 12-task benchmark whether the **crossover curvature** $\Delta H = H(15\text{m}, 45\text{m}) - H(1\text{h}, 3\text{h})$ and **increment skewness** $\mathcal{A}(30\text{m}), \mathcal{A}(2\text{h})$ capture orthogonal signal beyond `acf_30m` and `acf_int_3h`—specifically testing whether they separate **IR** (`shanghai_ir`, `hall_ir`) from **$\beta$-cell dysfunction** (`shanghai_betacell`, `hall_betacell`) and **Obesity** (`hall_obesity`, `cgmacros_obesity`).

### What Would Prove or Disprove It
* **Proof Criteria:**
  1. Adding the crossover curvature $\Delta H$ and multi-scale time-reversal asymmetry $\mathcal{A}(\tau)$ improves mean 12-task PR-AUC over the current `A3-TopK v3` baseline (`0.7352`), with specific gains on tasks where single-scale `acf_30m` + `acf_int_3h` underperform (`hall_obesity`, `hall_betacell`, `uci_betacell`).
  2. $\Delta H$ correlates negatively with HOMA-IR / insulin resistance across cohorts, directly validating Varela's multi-scale breakdown hypothesis without requiring 24h contiguous gap-free data.
* **Falsification Criteria:**
  1. If $H_{\text{fast}}, H_{\text{slow}}, \Delta H$ are $>95\%$ explained by a linear combination of `acf_30m` and `acf_int_3h`, and $\mathcal{A}(\tau)$ exhibits low day-to-day intraclass correlation ($\text{ICC} < 0.25$) across days of the same subject, then higher-order multi-scale increments are too noisy in short CGM windows to add transferable value.

---

## Direction 3 (The "Bet the Field" Synthesis): Episodic Cross-Person Mechanistic Pretraining (`Physio-TER`)

### Core Insight
The two largest discoveries in our entire analysis are complementary halves of the same puzzle:
1. **TER (`arXiv:2609.28199`)** proved that **how a representation is supervised to generalize across people** matters more than encoder depth: training the encoder through a differentiable, **identity-disjoint cross-person Ridge operator** (`fit on group F, score on disjoint group T` without refitting) adds **+7.69 pp PR-AUC** by explicitly penalizing person-specific nuisance variance and preventing dimensional rank collapse.
2. **Varela, Crenier, GlucoFM, and our `A3-TopK v3`** proved that **what physical operators are represented** determines whether the model can see non-glycemic insulin resistance and $\beta$-cell failure: TER's 336 heuristic targets lose **$-0.9\text{ pp}$ on IR** and **$-4.5\text{ pp}$ on $\beta$-cell function** because they lack multi-scale autocorrelation persistence, amplitude-invariant clearance rates, and fine-grained 5-minute derivative geometry.

**The synthesis (`Physio-TER`):** Replace JEPA's patch-prediction loss (which collapses to a 1D mean-glucose manifold with $66\%$ variance in PC1) with **Episodic Cross-Person Differentiable Ridge Transfer** over a **Mechanistic Physiological Operator Bank** (combining baseline distribution, multi-scale autocorrelation/fractal crossover, amplitude-invariant clearance kinetics, and clock-locked nocturnal/prandial phase moments), plus **within-subject cross-day dynamical kernel invariance**.

### Why It Is Novel (What Existing Papers Miss)

| Dimension | GlucoFM (`2605.30865`) | TER (`2609.28199`) | Current CGM-FM (`A3-TopK v3`) | Proposed **`Physio-TER`** |
| :--- | :--- | :--- | :--- | :--- |
| **Pretraining Objective** | Masked patch MCR + 1-hour TD JEPA | Episodic cross-person Ridge on 336 heuristic targets | Next-patch JEPA + auxiliary MSE on 13 stats | **Episodic cross-person Ridge on mechanistic operators + cross-day kernel invariance** |
| **Representation Spectrum** | Rank-collapsed (PC1 = 66% var; trailing PCs hurt probing) | High-rank (`146-D`, positive cross-person agreement $a_Q = +0.30$) | Hybrid: 4 pretrain PCs + 8 bypassed closed-form functionals | **Unified full-rank ($d \approx 16\text{–}32$) cross-person transferable physiological coordinates** |
| **IR & $\beta$-Cell Sensitivity** | Strong on 24h dense (`58.8%` overall), weak multi-day | **Weak on IR (`-0.9 pp`) & $\beta$-cell (`-4.5 pp`)** due to $\ge 30\text{ mg/dL}$ cutoff & 15m clock | Strong (`0.7352` 12-task), but encoder only contributes 4 PCs | **Strong on both:** 5m multi-scale ACF + amplitude-invariant $k_{\text{disp}}, \kappa_{\text{brake}}$ + nocturnal floor |
| **Subject vs. Meal Separation** | None | Multi-day mean/spread pooling | Subject mean pooling | **Explicit cross-day invariance on intrinsic clearance parameters vs. daily meal forcing** |

### Mathematical Architecture of `Physio-TER`

```mermaid
flowchart LR
    subgraph Input["Multi-Day / 24h CGM Trace G_{s,d}(t), Mask M_{s,d}(t)"]
        X["5-min Masked Grid + Circular Clock θ(t)"]
    end

    subgraph Encoder["Dual-Stream + Odd/Even Temporal Encoder f_θ"]
        DS["Causal State S(t) + Fast Event E(t)\n+ Time-Reversal Odd Branch z_odd(t)"]
        Z["Compact Representation z_{s,d} ∈ ℝ^d (d=16..24)"]
        DS --> Z
    end

    subgraph Targets["Mechanistic Target Bank y_{s,d} ∈ ℝ^K (Label-Free)"]
        T1["1. Glycemic State & Quantile Anchors (TIR, q90, CV)"]
        T2["2. Multi-Scale Fractal & ACF Spectrum (acf_30m, acf_int_3h, ΔH, A(τ))"]
        T3["3. Deconvolved System-ID Operators (k_disp, κ_brake, tail_ratio)"]
        T4["4. Circadian Phase-Locked Operators (Nocturnal Floor 01-05h, Dawn Slope 04-07h)"]
    end

    subgraph MetaObj["Episodic Cross-Person Transfer Loss (No Disease Labels)"]
        Split["Random Subject Split: Fit Group F vs. Disjoint Test Group T"]
        Ridge["Closed-Form Ridge on F:\nW*(F) = (Z_F^T Z_F + λI)^{-1} Z_F^T Y_F"]
        Score["Cross-Group Transfer Loss on T:\nL_transfer = || Y_T - Z_T W*(F) ||_H + β L_within_subject(z_{s,d1}, z_{s,d2})"]
        Split --> Ridge --> Score
    end

    X --> Encoder
    X --> Targets
    Z --> Split
    Targets --> Split
```

#### 1. The Mechanistic Evidence Target Bank $y_{s,d} \in \mathbb{R}^K$ ($K \approx 48\text{–}64$, strictly label-free)
Instead of TER's 336 redundant targets with hard $30\text{ mg/dL}$ excursion thresholds, construct a physically complete, scale-balanced target bank across four physiological families:
1. **Family I — Glycemic Set-Point & Distributional Anchors:** Mean, log-SD, CV, quantiles ($q_{10}, q_{50}, q_{90}$), continuous log-odds Time-in-Range $[70, 140]$ and $[70, 180]$, and continuous glycemic risk indices (LBGI/HBGI).
2. **Family II — Multi-Scale Autocorrelation & Fractal Crossover (Varela/Crenier):** Exact mask-aware $\rho(15\text{m}), \rho(30\text{m}), \rho(1\text{h}), \rho(2\text{h})$, integrated persistence $\int_0^{3\text{h}} \rho(\tau)d\tau$, fast scaling slope $H(15\text{m}, 45\text{m})$, slow homeostatic slope $H(1\text{h}, 3\text{h})$, crossover curvature $\Delta H$, and Sample Entropy proxy / spectral entropy.
3. **Family III — Deconvolved System-ID & Time-Reversal Kinetics (Direction 1 & 2):** Amplitude-invariant fractional clearance rate $k_{\text{disp}}$, rising braking curvature $\kappa_{\text{brake}}$, 2h-to-1h post-peak retention ratio, and increment skewness $\mathcal{A}(30\text{m}), \mathcal{A}(2\text{h})$.
4. **Family IV — Clock-Locked Circadian & Hepatic Operators:** Unforced nocturnal basal floor (01:00–05:00 mean & stability), dawn hepatic surge slope (04:00–07:00), daytime-to-nocturnal mean ratio, and first two circular Fourier harmonics $(a_1, b_1, a_2, b_2)$.

#### 2. The Episodic Cross-Person Differentiable Ridge Loss ($\mathcal{L}_{\text{X-Ridge}}$)
During unsupervised pretraining on unlabeled subjects:
* In each batch, partition subjects into two **strictly subject-disjoint sets**: Fitting subjects $\mathcal{F}$ and Transfer subjects $\mathcal{T}$ ($\mathcal{F} \cap \mathcal{T} = \emptyset$).
* Fit the closed-form Ridge regression map from representation $Z_{\mathcal{F}} \in \mathbb{R}^{N_{\mathcal{F}} \times d}$ to standardized mechanistic targets $Y_{\mathcal{F}} \in \mathbb{R}^{N_{\mathcal{F}} \times K}$ **using only group $\mathcal{F}$**:
  $$W^*(\mathcal{F}) \;=\; \big(Z_{\mathcal{F}}^\top Z_{\mathcal{F}} + \lambda_{\text{meta}} N_{\mathcal{F}} I_d\big)^{-1} Z_{\mathcal{F}}^\top Y_{\mathcal{F}}$$
* Evaluate the prediction error **on the held-out subjects $\mathcal{T}$ without refitting $W^*(\mathcal{F})$**, backpropagating through the matrix inverse (`torch.linalg.solve`) into the encoder parameters $\theta$:
  $$\mathcal{L}_{\text{X-Ridge}}(\theta) \;=\; \frac{1}{N_{\mathcal{T}} K} \left\| Y_{\mathcal{T}} - Z_{\mathcal{T}}(\theta)\, W^*(\mathcal{F}; \theta) \right\|_{\text{Huber}}^2$$
* **Why this changes everything:** If an encoder dimension $z_j$ encodes a subject-specific artifact or non-transferable noise, $W^*(\mathcal{F})$ will fit to it on $\mathcal{F}$ and incur a **large penalty on $\mathcal{T}$**. The gradient of $\mathcal{L}_{\text{X-Ridge}}$ actively purges non-transferable nuisance variations and forces all $d$ coordinates of $z$ to align across different people!

#### 3. Within-Subject Cross-Day Physiological Invariance ($\mathcal{L}_{\text{trait}}$)
For subjects with multiple days $d_1 \neq d_2$, a subject's meal schedule changes daily, but their metabolic phenotype ($S_I, \Phi$) is stable over a week. Adding a contrastive/invariance alignment on the **intrinsic clearance subspace** $z^{\text{trait}}_{s,d_1} \approx z^{\text{trait}}_{s,d_2}$ further separates stable metabolic traits from daily dietary noise.

### How to Test It (Staged Experimental Protocol)
We can test this in two clean, falsifiable stages on our exact 12-task benchmark:

* **Stage 1 — Readout & Target-Bank Verification (No Pretraining Required, ~15 min):**
  Augment the `A3-TopK` functional bank with the new **Deconvolved System-ID + Fractal Crossover + Circadian Nocturnal** operators (Directions 1 & 2) and test whether **inner-fold cross-group stability selection / shrinkage** improves downstream 12-task nested CV PR-AUC over `0.7352`.
* **Stage 2 — Pretraining Objective Replacement (`Physio-TER` vs. `JEPA`):**
  Replace `CGMJepaModel`'s next-patch JEPA loss (`loss_jepa + 0.2 * loss_aux`) in `src/cgmfm/pretrain.py` with the **Episodic Cross-Person Differentiable Ridge Loss** ($\mathcal{L}_{\text{X-Ridge}} + \mathcal{L}_{\text{trait}}$) over the mechanistic target bank (`s42`, `s123`, `s456`, 30 epochs on the exact same pretraining corpus).
  - Measure the **effective rank** and **trailing-PC cross-person class agreement ($a_Q$)** of the learned encoder embeddings $z$.
  - Evaluate whether the learned encoder can now use $k = 8\text{–}16$ PCs (instead of collapsing after $k=4$ PCs) and outperform `0.7352` across the 3-checkpoint suite.

### What Would Prove or Disprove It
* **Proof Criteria:**
  1. **Elimination of Rank Collapse:** The pretrained encoder's PC1 variance share drops from `~66%` (in current JEPA) to `<35%`, and increasing the number of retained encoder PCs from $k=4$ to $k=12$ **improves** rather than degrades downstream 12-task PR-AUC.
  2. **Solving TER's Blind Spot:** Beats our `0.7352` 3-checkpoint baseline (`0.7541` ex-`colitis`) **and** achieves simultaneous gains on both **glycemic/severity tasks** and **non-glycemic IR/$\beta$-cell tasks** (`shanghai_ir`, `hall_ir`, `shanghai_betacell`, `hall_betacell`).
* **Falsification Criteria:**
  1. If pretraining with $\mathcal{L}_{\text{X-Ridge}}$ improves encoder effective rank, but the learned representation still adds zero gain over computing the closed-form mechanistic operators directly at readout time, then at the current dataset scale (`~1,000` subjects), closed-form biophysical operators + shrinkage readout represent the Bayes-optimal ceiling without needing neural feature extraction.

---

## Summary Comparison & Recommended Execution Order

| Priority | Direction | Core Mechanism | Effort | Primary Target Tasks | Expected Impact |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1 (Immediate)** | **Direction 1 + 2 Readout Operators** (`Deconv-SysID` + `Fractal-Flow`) | Meal-amplitude-invariant clearance $k_{\text{disp}}$, braking curvature $\kappa_{\text{brake}}$, nocturnal floor, and gap-safe fractal crossover $\Delta H$ + time-reversal $\mathcal{A}(\tau)$ | Low (Closed-form in `model.py`) | IR (`hall_ir`, `shanghai_ir`, `uci_ir`), $\beta$-cell (`hall_betacell`, `shanghai_betacell`), Obesity (`hall_obesity`) | **+0.5 to +1.5 pp** over `0.7352`, directly testing physiological novelty |
| **2 (Core Bet)** | **Direction 3 Pretraining** (`Physio-TER`) | Replace next-patch JEPA with identity-disjoint differentiable Ridge transfer (`fit on F, score on T`) over the mechanistic target bank + cross-day trait invariance | Medium (`pretrain.py` + 3 seeds) | All 12 tasks (fixes encoder rank collapse beyond $k=4$ PCs) | **+1.5 to +3.0 pp** on encoder-only and hybrid probing; foundational paper contribution |
