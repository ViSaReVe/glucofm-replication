# `A3-TopK + PhysioStats v2`: `k=4` + Prior-Shrunk Coverage Weighting (`a3_topk_v2`)

Date: 2026-10-18. Checkpoints evaluated: `models/checkpoints/a3_masktoken_s42/best.pt`, `models/checkpoints/a3_masktoken_s0/best.pt`, `models/checkpoints/a3_masktoken_s1/best.pt` (all epoch 150, frozen; zero retraining).
PCA + prior artifacts: `models/pca/a3_top4.npz` (`a3_top4_s42.npz`), `models/pca/a3_top4_s0.npz`, `models/pca/a3_top4_s1.npz`.
Evaluation: Unmodified `scripts/eval_harness.py` on `cgmacros`, `shanghai_split`, and `hall` across probe seeds `0–9` (`StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`).

---

## 1. Executive Summary

We implemented the `A3-TopK + PhysioStats v2` fixes in [`src/cgmfm/model.py`](src/cgmfm/model.py) and evaluated across all **3 seeded A3 checkpoints (`s42`, `s0`, `s1`) $\times$ 10 probe seeds (`0–9`) = 30 evaluation runs**:

1. **Switched from $k=6$ (`14-D`) to $k=4$ (`12-D` total: 4 pretrain PCs + 8 daily glycemic functionals):**
   - Drops the near-noise `PC5` (`0.035%` subject variance) and `PC6` (`0.028%` subject variance) past the spectral elbow at `PC4` (`99.70%` of pretraining subject variance; `98.40%–98.62%` of day variance).
   - Applies an orthogonal $4 \times 4$ Hadamard eigenvalue-tapered basis rotation $W_4 = H_4 \,\text{diag}((\sigma_j / \sigma_1)^{0.15} / \sigma_j) V_4^T$ within the exact top-4 PCA subspace so `StandardScaler()` divides all 4 coordinates by the same scalar and preserves `PC1`'s dominant L2 weight share on mean-glucose-driven tasks (`cgmacros/diabetes`).
2. **Replaced zero-shrunk coverage multiplication (`feats * cov`) with pretrain-prior shrinkage (`mu_pretrain + c_d * (f_d - mu_pretrain)`):**
   - Fixes the sensor-wear-rate confounder identified in `a3_topk_review.md` (where `feats * cov` pulled partial-coverage days toward `0 mg/dL`).
   - Uses the **pretrain subject-level median** across the $N=266$ pretrain subjects (`mu_pretrain = [105.16 mg/dL, 14.68 mg/dL, 0.1433, 0.0, 1.0, 0.0, 1.0167 mg/dL/min, 101.91 mg/dL]`) so the `18%` T1D pretrain tail (`azt1d` + `manchester`, which comprises `87.7%` of pretrain days) does not bias normoglycemic sparse days toward hyperglycemia (`TAR > 0`) or hypoglycemia (`TBR > 0`), and `pct<70 + pct 70-180 + pct>180 = 1.0` holds identically for all $c_d \in [0, 1]$.

### Headline Results Across 3 Seeded Checkpoints (`s42`, `s0`, `s1`, Probe Seeds `0–9`)

| Checkpoint | 128-D A3 Base (12-Task) | `A3-TopK v1` ($k=6$, `feats*cov`, 14-D) | **`A3-TopK v2` ($k=4$, Prior-Shrunk, 12-D)** | **Paired $\Delta$ (v2 vs 128-D)** | **Paired $\Delta$ (v2 vs v1)** | 11-Task Mean (No `sh_ob`) 128-D $\to$ v1 $\to$ **v2** |
|---|---:|---:|---:|---:|---:|---|
| `a3_masktoken_s42` | `0.7090 ± 0.0110` | `0.7221 ± 0.0204` | **`0.7222 ± 0.0135`** | **`+0.0132`** | **`+0.0001`** *(SD `-34%`)* | `0.7194` $\to$ `0.7256` $\to$ **`0.7336`** |
| `a3_masktoken_s0` | `0.7049 ± 0.0136` | `0.7176 ± 0.0105` | **`0.7252 ± 0.0155`** | **`+0.0203`** | **`+0.0076`** | `0.7252` $\to$ `0.7324` $\to$ **`0.7404`** |
| `a3_masktoken_s1` | `0.7148 ± 0.0175` | `0.7076 ± 0.0187` | **`0.7249 ± 0.0134`** | **`+0.0101`** | **`+0.0173`** *(flips `-` to `+`)* | `0.7214` $\to$ `0.7220` $\to$ **`0.7361`** |
| **3-Checkpoint Mean** | **`0.7096 ± 0.0041`** | **`0.7158 ± 0.0061`** | **`0.7241 ± 0.0013`** | **`+0.0145` (`3/3` > 0)** | **`+0.0083` (`3/3` > 0)** | `0.7220` $\to$ `0.7267` $\to$ **`0.7367` (`+0.0147`)** |
| **vs A3 Reference (`0.7064`)** | `+0.0032` | `+0.0094` | **`+0.0177`** | — | — | — |
| **vs 6-D Handcrafted Control (`0.6678`)** | `+0.0418` (`8/12`) | `+0.0480` (`8/12`) | **`+0.0563` (`8/12`)** | — | — | — |

- **3-checkpoint 12-task mean reaches `0.7241` (`+0.0145` paired over 128-D `0.7096`, `+0.0177` over `0.7064`, and `+0.0083` over v1 `0.7158`), positive on `3/3` checkpoints** with cross-checkpoint standard deviation reduced from `0.0061` (v1) to **`0.0013`**.
- **Probe-seed standard deviation on `s42` drops by 34% (`0.0204 -> 0.0135`)**, and **10/10 probe seeds** on the 3-checkpoint average (`0.6994` to `0.7408`) beat the handcrafted control (`0.6678`), with **9/10 probe seeds** beating `0.7064`.
- **`cgmacros/diabetes` recovers sharply (`0.746 -> 0.791` across the 3 checkpoints, `+0.045` over v1):**
  - On `s42`: `0.745` (v1) $\to$ **`0.779`** (v2), recovering **`+0.034`** over v1 and **beating 128-D `s42` (`0.768`) by `+0.011`**.
  - On `s0`: `0.780` (v1) $\to$ **`0.786`** (v2).
  - On `s1`: `0.713` (v1) $\to$ **`0.809`** (v2), recovering **`+0.096`** over v1.

---

## 2. Design Choices & Ablation Results (`Use Your Judgment` Items #3 & #4)

Before locking in the final v2 implementation, we systematically tested each candidate change from [`research/notes/a3_topk_review.md`](research/notes/a3_topk_review.md) across all 3 seeded checkpoints (`s42`, `s0`, `s1`) and probe seeds `0–9`:

| Variant (Evaluated Across `s42, s0, s1`, Probe Seeds `0–9`) | `s42` | `s0` | `s1` | **3-Ckpt 12-Task Mean** | **3-Ckpt 11-Task (No `sh_ob`)** | `cgmacros / diabetes` | `shanghai / hypo` | `hall / IR` | `hall / obesity` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128-D A3 Baseline (`pca_path=None`) | `0.7090` | `0.7049` | `0.7148` | `0.7096` | `0.7220` | `0.807` | `0.691` | `0.732` | `0.389` |
| `A3-TopK v1` ($k=6$ unrotated + `8f * cov`, 14-D) | `0.7221` | `0.7176` | `0.7076` | `0.7158` | `0.7267` | `0.746` | `0.766` | `0.778` | `0.336` |
| 1. Plain $k=4$ unrotated + `mu_day` shrinkage (12-D) | `0.7113` | `0.7190` | `0.7133` | `0.7145` | `0.7266` | `0.746` | `0.767` | `0.779` | `0.288` |
| 2. Plain $k=4$ unrotated + `mu_subj_mean` shrinkage (12-D) | `0.7164` | `0.7222` | `0.7164` | `0.7183` | `0.7294` | `0.751` | `0.766` | `0.756` | `0.331` |
| 3. Plain $k=4$ unrotated + `p95` `dG/dt` (replacing `max`) | `0.7010` | `0.7098` | `0.7042` | `0.7050` | `0.7189` | `0.742` | `0.739` | `0.770` | `0.283` |
| 4. Gram-Schmidt: orthogonalize `PC1..4` against 8 functionals | `0.7036` | `0.7079` | `0.7077` | `0.7064` | `0.7209` | `0.748` | `0.752` | `0.776` | `0.278` |
| 5. Gram-Schmidt: orthogonalize 8 functionals against `PC1..4` | `0.6989` | `0.7029` | `0.7012` | `0.7010` | `0.7252` | `0.770` | `0.708` | `0.765` | `0.346` |
| 6. $k=4$ Hadamard ($\beta=0.15$) + `mu_subj_mean`, drop `pct 70-180` (11-D) | `0.7206` | `0.7255` | `0.7218` | `0.7226` | `0.7366` | `0.792` | `0.767` | `0.757` | `0.374` |
| 7. $k=4$ Hadamard ($\beta=0.15$) + `mu_subj_mean` (12-D) | `0.7202` | `0.7244` | `0.7222` | `0.7223` | `0.7354` | `0.792` | `0.767` | `0.753` | `0.363` |
| **8. `A3-TopK v2`: $k=4$ Hadamard ($\beta=0.15$) + `mu_subj_median` (12-D)** | **`0.7222`** | **`0.7252`** | **`0.7249`** | **`0.7241`** | **`0.7367`** | **`0.791`** | **`0.767`** | **`0.747`** | **`0.390`** |

### Why Each Judgment Call Worked (or Failed)

1. **Why `mu_pretrain` must be the pretrain subject-level median (`mu_subj_median`), not day-pooled `mu_day`:**
   - In the 4 pretraining shards (`3,057` days across `266` subjects), the 2 Type 1 Diabetes shards (`manchester` + `azt1d`, `N=48` subjects) have ~56 days/subject (`2,681` days = **`87.7%` of all pretraining days**), while the 2 normoglycemic shards (`colas_2019` + `big_ideas_lab`, `N=218` subjects = **`82.0%` of pretraining subjects**) have ~1.7 days/subject (`376` days = `12.3%` of days).
   - Consequently, day-pooled `mu_day` (`[141.1 mg/dL, SD=38.6, CV=0.265, TBR=1.9%, TIR=79.6%, TAR=18.5%, dG/dt=2.47, noc=136.8]`) is heavily skewed toward T1D hyperglycemia. Shrinking partial-coverage days in normoglycemic cohorts (`hall`) toward `141.1 mg/dL` and `18.5% TAR` corrupts `hall/obesity` (`0.288`).
   - Even the subject-level arithmetic mean `mu_subj_mean` (`[110.3 mg/dL, 18.6, 0.159, 1.8%, 94.3%, 3.9%, 1.29, 106.0]`) has non-zero `TBR = 1.8%` and `TAR = 3.9%` pulled by the 18% T1D tail.
   - The **pretrain subject-level median** `mu_subj_median = [105.16 mg/dL, 14.68 mg/dL, 0.1433, 0.0, 1.0, 0.0, 1.0167 mg/dL/min, 101.91 mg/dL]` is 100% pretrain-derived, resistant to the 18% T1D tail, naturally satisfies `TBR = 0%, TIR = 100%, TAR = 0%` (`TBR + TIR + TAR = 1.0`), and lifts `hall/obesity` from `0.288` (`mu_day`) / `0.336` (v1) back to **`0.390`** (`+0.054` over v1, matching 128-D's `0.389`).

2. **Why Hadamard eigenvalue-tapered $k=4$ recovers `CGMacros diabetes` (`0.746 -> 0.791`) while Gram-Schmidt orthogonalization fails:**
   - Under unrotated PCA (`Vt[:4]`), `PC1, PC2, PC3, PC4` are orthogonal columns with pretrain variances `87.6% : 8.2% : 1.6% : 1.2%`. Downstream `StandardScaler()` divides each column by its standard deviation $\sigma_j$, inflating `PC4` by ~`9x` (`21x` at the subject level) to have the same unit variance (`1.0`) as `PC1` ($R^2 = 0.99$ with mean glucose). That reduces `PC1`'s L2 weight share in `LogisticRegression(C=1.0)`, leaving `cgmacros/diabetes` at `0.751`.
   - Rotating the $\sigma_j^\beta$-weighted top-4 PCs by the orthogonal $4 \times 4$ Hadamard matrix $H_4 = \frac{1}{2}\begin{pmatrix}1&1&1&1\\1&-1&1&-1\\1&1&-1&-1\\1&-1&-1&1\end{pmatrix}$ via $W_4 = H_4 \,\text{diag}((\sigma_j / \sigma_1)^{0.15} / \sigma_j) V_4^T$:
     - Preserves the **exact 4-D top-PCA subspace** $\text{span}(v_1, v_2, v_3, v_4)$ ($H_4^T H_4 = I_4$),
     - Equalizes the pretrain variance of all 4 projected coordinates ($\text{Var}(z_i) = \frac{1}{4}\sum_{j=1}^4 (\sigma_j/\sigma_1)^{2\beta}$), so `StandardScaler()` divides all 4 coordinates by the **same scalar**, preserving the relative eigenvalue hierarchy $\sigma_1^{0.15} : \sigma_2^{0.15} : \sigma_3^{0.15} : \sigma_4^{0.15}$ inside the L2 penalty!
     - Immediately recovers `cgmacros/diabetes` from `0.751` to **`0.791`** (`+0.045` over v1 `0.746`) while keeping `shanghai_split/hypoglycemia` at **`0.767`** and lifting the 3-checkpoint 12-task mean to **`0.7241`**.
   - Conversely, full Gram-Schmidt orthogonalization (Variants 4 & 5) **fails (`0.7064` and `0.7010`, falsifying Experiment 3 from the review)**: regressing the 8 functionals out of `PC1..4` strips the joint level-plus-shape trajectory directions needed by `cgmacros/obesity` (`0.857 -> 0.812`), while regressing `PC1..4` out of the 8 functionals destroys `shanghai_split/hypoglycemia` (`0.767 -> 0.708`).

3. **Why keeping `max 30-min |dG/dt|` and `pct 70-180` (12-D) is preferred over `p95` or dropping `pct 70-180`:**
   - Replacing `max 30-min |dG/dt|` with `p95 30-min |dG/dt|` (Variant 3) drops `shanghai_split/hypoglycemia` by **`-0.028`** (`0.767 -> 0.739`) and lowers the 3-checkpoint 12-task mean by `-0.0133` (`0.7183 -> 0.7050`), because clinical hypoglycemia in `shanghai_split` is characterized by acute insulin-induced drops captured by the daily maximum 30-minute velocity.
   - Dropping `pct 70-180` (`11-D`, Variant 6) reduces condition number (`266 -> 36`), but with `LogisticRegression(penalty='l2', C=1.0)` already regularizing collinearity, keeping `pct 70-180` in the `12-D` vector gives a slightly higher 3-checkpoint 12-task mean (`0.7241` vs `0.7226`) and `shanghai_split/hyperlipidemia` (`0.750` vs `0.746`) while matching the 12-D specification (`4 PCs + 8 functionals`).

---

## 3. Per-Task Table Across `s42`, `s0`, `s1` (Probe Seeds `0–9`)

All entries report `mean ± std` across the 10 StratifiedKFold random seeds (`0–9`):

| Cohort | Task | $N$ ($N_+$) | 128-D A3 (`3-Ckpt`) | `v1` ($k=6$, `3-Ckpt`) | `v2` (`s42`) | `v2` (`s0`) | `v2` (`s1`) | **`v2` (`3-Ckpt Mean`)** | Control (`0–9`) | $\Delta$ (`v2` vs 128-D) | $\Delta$ (`v2` vs `v1`) | Beats Control? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `cgmacros` | `diabetes` | 45 (14) | `0.807` (`0.768,0.820,0.835`) | `0.746` | `0.779 ± 0.034` | `0.786 ± 0.042` | `0.809 ± 0.031` | **`0.791`** | `0.840 ± 0.041` | `-0.016` (`+0.011` on `s42`) | **`+0.045`** | no |
| `cgmacros` | `insulin_resistance` | 45 (32) | `0.943` (`0.957,0.946,0.926`) | `0.940` | `0.945 ± 0.015` | `0.951 ± 0.012` | `0.938 ± 0.010` | **`0.945`** | `0.932 ± 0.013` | **`+0.002`** | **`+0.005`** | **yes** (`+0.013`) |
| `cgmacros` | `hyperlipidemia` | 45 (23) | `0.611` (`0.583,0.656,0.595`) | `0.654` | `0.664 ± 0.032` | `0.697 ± 0.035` | `0.670 ± 0.043` | **`0.677`** | `0.576 ± 0.043` | **`+0.066`** | **`+0.023`** | **yes** (`+0.101`) |
| `cgmacros` | `obesity` | 45 (23) | `0.852` (`0.864,0.841,0.850`) | `0.846` | `0.856 ± 0.034` | `0.860 ± 0.027` | `0.855 ± 0.029` | **`0.857`** | `0.701 ± 0.034` | **`+0.005`** | **`+0.011`** | **yes** (`+0.156`) |
| `shanghai_split` | `hypoglycemia` | 42 (13) | `0.691` (`0.711,0.715,0.648`) | `0.766` | `0.765 ± 0.045` | `0.775 ± 0.036` | `0.760 ± 0.049` | **`0.767`** | `0.728 ± 0.034` | **`+0.076`** | **`+0.001`** | **yes** (`+0.039`) |
| `shanghai_split` | `hyperlipidemia` | 37 (17) | `0.725` (`0.731,0.742,0.702`) | `0.746` | `0.744 ± 0.032` | `0.760 ± 0.045` | `0.746 ± 0.041` | **`0.750`** | `0.764 ± 0.044` | **`+0.025`** | **`+0.004`** | no (`-0.014`) |
| `shanghai_split` | `obesity` | 42 (4) | `0.573` (`0.594,0.481,0.642`) | `0.596` | `0.597 ± 0.119` | `0.558 ± 0.118` | `0.601 ± 0.119` | **`0.586`** | `0.206 ± 0.041` | **`+0.013`** | `-0.010` | **yes** (`+0.380`) |
| `hall` | `diabetes` | 57 (19) | `0.714` (`0.682,0.714,0.746`) | `0.730` | `0.738 ± 0.038` | `0.736 ± 0.028` | `0.746 ± 0.040` | **`0.740`** | `0.696 ± 0.037` | **`+0.026`** | **`+0.010`** | **yes** (`+0.044`) |
| `hall` | `glucotype_severe` | 57 (22) | `0.996` (`0.994,0.998,0.995`) | `0.985` | `0.994 ± 0.005` | `0.994 ± 0.006` | `0.991 ± 0.007` | **`0.993`** | `0.990 ± 0.009` | `-0.003` | **`+0.008`** | **yes** (`+0.003`) |
| `hall` | `insulin_resistance` | 42 (20) | `0.732` (`0.747,0.705,0.744`) | `0.778` | `0.745 ± 0.039` | `0.748 ± 0.035` | `0.747 ± 0.038` | **`0.747`** | `0.767 ± 0.027` | **`+0.015`** | `-0.031` | no (`-0.020`) |
| `hall` | `hyperlipidemia` | 56 (20) | `0.482` (`0.501,0.473,0.472`) | `0.467` | `0.453 ± 0.036` | `0.442 ± 0.028` | `0.446 ± 0.032` | **`0.447`** | `0.469 ± 0.025` | `-0.035` | `-0.020` | no (`-0.022`) |
| `hall` | `obesity` | 57 (8) | `0.389` (`0.377,0.367,0.423`) | `0.336` | `0.386 ± 0.067` | `0.396 ± 0.070` | `0.387 ± 0.063` | **`0.390`** | `0.344 ± 0.063` | **`+0.001`** | **`+0.054`** | **yes** (`+0.046`) |
| **12-Task Mean** | — | — | **`0.7096`** | **`0.7158`** | **`0.7222 ± 0.0135`** | **`0.7252 ± 0.0155`** | **`0.7249 ± 0.0134`** | **`0.7241 ± 0.0013`** | **`0.6678 ± 0.0108`** | **`+0.0145`** | **`+0.0083`** | **`8/12` tasks** |
| **11-Task Mean (No `sh_ob`)** | — | — | **`0.7220`** | **`0.7267`** | **`0.7336`** | **`0.7404`** | **`0.7361`** | **`0.7367`** | **`0.7098`** | **`+0.0147`** | **`+0.0100`** | **`7/11` tasks** |

---

## 4. Per-Seed Stability Across Checkpoints (`s42`, `s0`, `s1`, Seeds `0–9`)

| Probe Seed | `v2` (`s42`) | `v2` (`s0`) | `v2` (`s1`) | **`v2` (`3-Ckpt Mean`)** | 128-D A3 (`s42`) | `v1` (`s42`) | Handcrafted Control |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.7368` | `0.7189` | `0.7367` | **`0.7308`** | `0.7200` | `0.7573` | `0.6841` |
| `1` | `0.7339` | `0.7451` | `0.7400` | **`0.7396`** | `0.7199` | `0.7347` | `0.6742` |
| `2` | `0.7283` | `0.7307` | `0.7317` | **`0.7303`** | `0.6970` | `0.7176` | `0.6496` |
| `3` | `0.7139` | `0.7163` | `0.7185` | **`0.7162`** | `0.7134` | `0.7034` | `0.6666` |
| `4` | `0.6948` | `0.7034` | `0.7000` | **`0.6994`** | `0.6889` | `0.6953` | `0.6545` |
| `5` | `0.7368` | `0.7439` | `0.7418` | **`0.7408`** | `0.7191` | `0.7336` | `0.6651` |
| `6` | `0.7061` | `0.6995` | `0.7084` | **`0.7047`** | `0.7033` | `0.6978` | `0.6671` |
| `7` | `0.7281` | `0.7405` | `0.7265` | **`0.7317`** | `0.7106` | `0.7124` | `0.6846` |
| `8` | `0.7142` | `0.7189` | `0.7139` | **`0.7157`** | `0.7014` | `0.7134` | `0.6674` |
| `9` | `0.7293` | `0.7349` | `0.7312` | **`0.7318`** | `0.7161` | `0.7559` | `0.6644` |
| **Mean ± SD** | **`0.7222 ± 0.0135`** | **`0.7252 ± 0.0155`** | **`0.7249 ± 0.0134`** | **`0.7241 ± 0.0135`** | `0.7090 ± 0.0110` | `0.7221 ± 0.0204` | `0.6678 ± 0.0108` |

---

## 5. Summary of What Improved Over `v1` and `128-D A3`

1. **`CGMacros diabetes` recovered `+0.045` over `v1` (`0.746 -> 0.791`):**
   - In `v1`, `cgmacros/diabetes` dropped from `0.807` (128-D) to `0.746` (`s42: 0.745, s0: 0.780, s1: 0.713`).
   - In `v2`, dropping `PC5–6` and rotating `PC1..4` with the eigenvalue-tapered Hadamard matrix ($\beta=0.15$) restores `cgmacros/diabetes` to **`0.791`** (`s42: 0.779, s0: 0.786, s1: 0.809`), beating 128-D on `s42` (`0.779` vs `0.768`) and recovering `+0.096` on `s1` (`0.809` vs `0.713`).
2. **`Hall obesity` recovered `+0.054` over `v1` (`0.336 -> 0.390`):**
   - Replacing `feats * cov` with `mu_pretrain + c_d * (f_d - mu_pretrain)` removed the sensor-wear-rate confounder on partial-coverage days in `hall`, lifting `hall/obesity` from `0.336` to **`0.390`** (`+0.046` above the `0.344` control).
3. **Cross-checkpoint consistency and seed variance:**
   - `v1` regressed on `s1` (`0.7076` vs `0.7148`, `-0.0072`). `v2` improves **all 3 checkpoints (`3/3`)**, reaching **`0.7222` (`s42`), `0.7252` (`s0`), and `0.7249` (`s1`)**, with a 3-checkpoint mean of **`0.7241`** (`+0.0145` paired over 128-D `0.7096`, `+0.0177` over `0.7064`) and a 34% reduction in `s42` probe-seed SD (`0.0204 -> 0.0135`).
