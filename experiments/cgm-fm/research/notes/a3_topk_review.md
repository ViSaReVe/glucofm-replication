# Critical Review: `A3-TopK + PhysioStats` (`a3_topk_physiostats`)

Date: 2026-10-18. Reviewer: Vidya (critical audit mode).
Files audited: [`research/notes/a3_topk_physiostats.md`](research/notes/a3_topk_physiostats.md), `git diff src/cgmfm/model.py`, [`models/pca/a3_top6.npz`](models/pca/a3_top6.npz), and read-only cross-checkpoint / $k$-sweep diagnostics. No code modified.

---

## 1. Line-by-Line Verification

### 1.1 Is the PCA truly leakage-free?
- **Yes — strictly pretrain-only.** [`models/pca/a3_top6.npz`](models/pca/a3_top6.npz) was fit exclusively on the `3,057` days (`266` subjects) of the 4 pretraining shards (`big_ideas_lab`, `colas_2019`, `azt1d`, `manchester`) encoded with `a3_masktoken_s42/best.pt` (`pca_path=None`). No evaluation shard (`cgmacros`, `shanghai`, `hall`) was loaded during PCA fitting.
- **Important nuance in the `>99.5%` variance claim:**
  - In `a3_top6.npz`, the stored day-level explained variance ratios are:
    $$\text{PC1: } 87.565\%, \quad \text{PC2: } 8.202\%, \quad \text{PC3: } 1.643\%, \quad \text{PC4: } 1.209\%, \quad \text{PC5: } 0.343\%, \quad \text{PC6: } 0.206\%$$
  - Cumulative **day-level** variance across the 3,057 pretraining days is **`99.1687%`** (below `99.5%`; reaching `99.5%` at the day level requires 9 PCs).
  - Cumulative **subject-level** variance across the 266 pretraining subjects is **`99.7619%`** (which clears `>99.5%`, and in fact already clears `99.6987%` at **$k=4$**).
  - Notice the **spectral cliff after `PC4`**: `PC4` accounts for `1.209%` of day variance (`0.208%` of subject variance), whereas `PC5` (`0.343%` day / `0.035%` subject) and `PC6` (`0.206%` day / `0.028%` subject) drop by $3.5\times\text{–}6\times$. Including `PC5` and `PC6` means `StandardScaler` in `probe_task()` inflates two near-noise components (`0.03%` subject variance each) to the exact same unit variance (`1.0`) as `PC1` (`95.8%` subject variance).

### 1.2 Are the 8 functionals computed correctly?
In [`src/cgmfm/model.py`](src/cgmfm/model.py#L209-L250), `compute_glycemic_functionals(values, mask)` computes `[mean, SD, CV, pct<70, pct 70-180, pct>180, max 30-min |dG/dt|, nocturnal (00-06h) mean]` from `v_mgdl = values * 40.0 + 120.0` using `mask`. While each daily formula is mask-aware, **there is a mathematical flaw in how Step 3's coverage weighting interacts with `embed_subjects()`**, plus two minor edge-case issues:

1. **The Unnormalized Coverage-Weight Flaw (`model.py:249` + `eval_harness.py:152`):**
   - `compute_glycemic_functionals` returns `feats * cov.unsqueeze(1)` where $c_{s,d} = n_{\text{obs}, s, d} / 288$.
   - `eval_harness.embed_subjects()` sums `encode()` across a subject's $M_s$ days and divides by $M_s$ (`counts[sid]`), **not** by $\sum_{d=1}^{M_s} c_{s,d}$.
   - Therefore, subject $s$'s aggregated functional vector is:
     $$\bar{f}_s = \frac{1}{M_s} \sum_{d=1}^{M_s} c_{s,d} f_{s,d} = \underbrace{\left(\frac{1}{M_s} \sum_{d=1}^{M_s} c_{s,d}\right)}_{\bar{c}_s \text{ (subject mean wear fraction)}} \cdot \underbrace{\left(\frac{\sum_{d=1}^{M_s} c_{s,d} f_{s,d}}{\sum_{d=1}^{M_s} c_{s,d}}\right)}_{\tilde{f}_s \text{ (true coverage-weighted mean)}}$$
   - Because $\bar{c}_s$ varies substantially across subjects within every evaluation cohort (`cgmacros`: `0.491` to `0.947`, `CV = 7.9%`; `hall`: `0.482` to `0.924`, `CV = 10.8%`), multiplying strictly positive level features (`mean ~ 120 mg/dL`, `nocturnal_mean ~ 115 mg/dL`) by $c_{s,d}$ without normalizing by $\bar{c}_s$ **confounds glucose level with sensor wear-time**: a hyperglycemic subject with `mean = 160 mg/dL` and $\bar{c}_s = 0.50$ gets $\bar{f}_{\text{mean}} = 80$, looking lower than a normoglycemic subject with `mean = 100 mg/dL` and $\bar{c}_s = 0.90$ ($\bar{f}_{\text{mean}} = 90$).
   - **Empirical proof of the distortion:** In `hall`, raw `PC1` correlates with true mean glucose at $r = 0.983$ ($R^2 = 0.966$), but correlates with `mean * cov` at only **$r = 0.647$ ($R^2 = 0.419$)**!
   - *How coverage weighting inside `encode()` should have been written:* Shrink sparse days toward a fixed pretraining reference baseline $\mu_{\text{ref}}$ rather than toward `0 mg/dL`:
     $$f^{\text{shrunk}}_{s,d} = \mu_{\text{ref}} + c_{s,d}\,(f_{s,d} - \mu_{\text{ref}})$$
     so a sparse day ($c_{s,d} \to 0$) defaults to neutral population glycemia (`120 mg/dL`) instead of `0 mg/dL`.
2. **`max 30-min |dG/dt|` (`model.py:231–237`) is a 2-point maximum:**
   - Taking `.max(dim=1)` of $|G_{t+6} - G_t|/30$ over the day returns the single largest 30-minute jump, which is sensitive to single-sample CGM compression/calibration artifacts (95th percentile of $|G_{t+6}-G_t|/30$ is more robust).
3. **Exact Linear Dependency Among Range Fractions (`model.py:226–228`):**
   - `pct<70 + pct 70-180 + pct>180 = 1.0` on every observed day (and after multiplying by `cov`, their sum equals $\bar{c}_s$).

### 1.3 Does the 14-D concatenation make sense? (6 PCs + 8 functionals, no overlap?)
- **No — the 6 PCs and 8 functionals have heavy overlap (multicollinearity).**
- Across our evaluation cohorts, `PC1` of A3 is already $R^2 = 0.966\text{–}0.993$ mean glucose. In the 14-D subject matrix:
  - On `cgmacros`, `PC1` correlates with `mean` at $r = 0.937$, with `pct>180` at $r = 0.919$, with `nocturnal_mean` at $r = 0.883$, with `SD` at $r = 0.841$, and with `pct 70-180` at $r = -0.821$.
  - On `shanghai_split`, `PC1` correlates with `mean` at $r = 0.968$, with `pct>180` at $r = 0.940$, with `pct 70-180` at $r = -0.850$, and with `nocturnal_mean` at $r = 0.816$.
- Because glycemic level is entered **five redundant times** (`PC1`, `mean`, `nocturnal_mean`, `pct>180`, `pct 70-180`) and the three TIR bins are linearly dependent, the standardized 14-D feature matrix is ill-conditioned:
  - Condition number $\sigma_1 / \sigma_{14}$ is **`265.7`** on `cgmacros`, **`368.8`** on `shanghai_split`, and **`158.3`** on `hall` (with trailing singular values `0.04–0.07`).

### 1.4 Is `+0.016` vs `0.706` real? (`8/10` seeds positive, $n=1$ checkpoint)
To test whether `0.722` on `a3_masktoken_s42` is a real generalizable improvement or an artifact of one checkpoint and one noisy task, we ran a read-only cross-checkpoint and $k$-sweep audit across **all 5 existing frozen A3 checkpoints** (`a3_masktoken_s42`, `a3_masktoken_s0`, `a3_masktoken_s1`, `a3_masktoken`, `a3_masktoken_rep1`), fitting pretrain-only PCA separately for each checkpoint:

| Checkpoint | 128-D Base (12-Task) | $k=6$ + 8 Func (`14-D`) | $\Delta$ ($k=6$ vs Base) | **$k=4$ + 8 Func (`12-D`)** | **$\Delta$ ($k=4$ vs Base)** | 11-Task (No `sh_ob`) Base $\to k=6 \to k=4$ |
|---|---:|---:|---:|---:|---:|---|
| `a3_masktoken_s42` | `0.7090 ± 0.0110` | `0.7221 ± 0.0199` | `+0.0131` | **`0.7269 ± 0.0165`** | **`+0.0179`** | `0.7194` $\to$ `0.7256` $\to$ **`0.7390`** |
| `a3_masktoken_s0` | `0.7049 ± 0.0136` | `0.7176 ± 0.0105` | `+0.0127` | **`0.7309 ± 0.0164`** | **`+0.0260`** | `0.7252` $\to$ `0.7324` $\to$ **`0.7379`** |
| `a3_masktoken_s1` | `0.7148 ± 0.0175` | `0.7076 ± 0.0187` | **`-0.0072`** | **`0.7218 ± 0.0158`** | **`+0.0070`** | `0.7214` $\to$ `0.7220` $\to$ **`0.7341`** |
| `a3_masktoken` | `0.7013 ± 0.0114` | `0.7086 ± 0.0210` | `+0.0073` | **`0.7129 ± 0.0111`** | **`+0.0116`** | `0.7300` $\to$ `0.7284` $\to$ **`0.7330`** |
| `a3_masktoken_rep1` | `0.7089 ± 0.0102` | `0.7377 ± 0.0139` | `+0.0288` | **`0.7312 ± 0.0161`** | **`+0.0223`** | `0.7233` $\to$ `0.7360` $\to$ **`0.7394`** |
| **3-Seed Mean (`s42,s0,s1`)** | **`0.7096`** | **`0.7158`** | **`+0.0062` (`2/3` > 0)** | **`0.7265`** | **`+0.0170` (`3/3` > 0)** | `0.7220` $\to$ `0.7267` $\to$ **`0.7370`** |
| **5-Ckpt Mean (All A3)** | **`0.7078`** | **`0.7187`** | **`+0.0109` (`4/5` > 0)** | **`0.7247`** | **`+0.0170` (`5/5` > 0)** | `0.7239` $\to$ `0.7289` $\to$ **`0.7367`** |

**Verdict on whether `+0.016` is real:**
1. **On `s42` at $k=6$, more than half (`57%`, `+0.0074` of `+0.0131`) of the gain over 128-D `s42` came from a single 4-positive task (`shanghai_split/obesity`: `0.594 -> 0.683`, SD `0.169`).** On the remaining 11 tasks, $k=6$ on `s42` gained only `+0.0062` (`0.7194 -> 0.7256`), and on `a3_masktoken_s1`, $k=6$ **lost `-0.0072`** overall (`0.7148 -> 0.7076`).
2. **However, the underlying mechanism IS real — and is much stronger at $k=4$ (`12-D`) than at $k=6$ (`14-D`):**
   - At **$k=4$**, **all 5 checkpoints improve (`5/5` positive on 12-task AND `5/5` positive on the 11 non-`sh_ob` tasks)**.
   - Across `{s42, s0, s1}`, $k=4$ reaches **`0.7265` (`+0.0170` paired over `0.7096`, `+0.0201` over `0.7064`)**, and on `s42`, `100%` of $k=4$'s `+0.0179` gain comes from the 11 well-powered tasks (`0.7194 -> 0.7390`, **`+0.0196`**, with `shanghai_split/obesity` untouched at `0.593` vs `0.594`).

### 1.5 Why did `CGMacros diabetes` drop `-0.031` (`-0.023` vs `s42`) while `Hall diabetes` rose `+0.033`?
Read-only component ablations on `a3_masktoken_s42` expose the exact mechanism:

| Feature Set Input to `probe_task (C=1)` | `cgmacros / diabetes` ($N=45, 14+$) | `hall / diabetes` ($N=57, 19+$) |
|---|---:|---:|
| **`PCA 1 only` (`1-D`, pure mean-glucose latent)** | **`0.8424 ± 0.0352`** | `0.6994 ± 0.0349` |
| `6-D Handcrafted Control` | `0.8395 ± 0.0411` | `0.6960 ± 0.0369` |
| `8-D PhysioStats only (cov-weighted)` | `0.8142 ± 0.0363` | **`0.7453 ± 0.0320`** |
| `128-D A3 Base` | `0.7676 ± 0.0432` | `0.6818 ± 0.0487` |
| `PCA 1..4 only` (`4-D`) | `0.7611 ± 0.0368` | `0.7383 ± 0.0347` |
| `PCA 1..6 only` (`6-D`) | `0.7258 ± 0.0394` | `0.7236 ± 0.0395` |
| `PCA 1..4 + 8-D PhysioStats` (`12-D`, $k=4$) | `0.7588 ± 0.0392` | **`0.7374 ± 0.0428`** |
| `PCA 1..6 + 8-D PhysioStats` (`14-D`, $k=6$) | `0.7450 ± 0.0375` | `0.7150 ± 0.0286` |

- **Why `CGMacros diabetes` dropped:** In CGMacros, `diabetes` is defined as `HbA1c >= 6.5` (14 overt T2D subjects vs 31 non-T2D). This task is a **1-D mean-glucose separation problem**: `PC1 alone (1-D)` scores **`0.8424`**, beating the `0.840` control! In the 128-D base embedding (`0.768`), `PC1` holds `95.5%` of total variance, so almost all 128 raw coordinates are noisy copies of `PC1`, and an L2 probe averages them into a decent level estimator. When we project to `PCA 1..6` and apply `StandardScaler`, PCA orthogonalizes `PC2..PC6` against `PC1` and `StandardScaler` scales all 6 orthogonal axes to unit variance (`1.0`). Thus `PC1` is reduced to $1/6$ of the variance budget while 5 orthogonal non-level axes (`PC2..6`, especially noisy `PC5–6`, which drop `PCA 1..4` from `0.761` to `0.726`) take $5/6$ of the degrees of freedom on 36 training subjects at $C=1$.
- **Why `Hall diabetes` rose (`+0.033` at $k=6$, `+0.056` at $k=4$):** In Hall (`eval_harness.py:125`), `diabetes` is defined as **`pre-diabetic OR diabetic`**, where 14 of the 19 positives are **normoglycemic/borderline pre-diabetics** (`HbA1c 5.7–6.4%`) whose mean glucose overlaps healthy subjects. Consequently, `PC1 alone (1-D)` scores only **`0.699`** on Hall diabetes. Separating Hall pre-diabetics requires **postprandial spike velocity (`max 30-min |dG/dt|`), nocturnal basal drift (`00-06h mean`), and excursion shape (`PC2..4`)** — which is why `PCA 1..4` (`0.738`) and the `8-D PhysioStats` (`0.745`) both beat `PC1` (`0.699`) and the 6-D control (`0.696`) by **`+0.040` to `+0.049`**!

---

## 2. Critique (Vidya's Lens)

1. **What is the weakest link in the current implementation?**
   - **Two flaws tied for #1:**
     1. **Unnormalized coverage multiplication (`feats * cov` in `model.py:249`):** Multiplying daily functionals by $n_{\text{obs}}/288$ inside `encode()` when `embed_subjects()` divides by $M_s$ (day count) instead of $\sum c_d$ multiplies every subject's functional vector by their **average sensor wear rate $\bar{c}_s$** (`0.48–0.95`), corrupting `mean` and `nocturnal_mean` across subjects with different wear compliance.
     2. **Keeping `PC5` and `PC6` ($k=6$ instead of $k=3\text{ or }4$):** `PC5` (`0.035%` subject variance) and `PC6` (`0.028%` subject variance) sit beyond the spectral elbow at `PC4` (`99.70%` subject variance). Once `StandardScaler` scales `PC5` and `PC6` to unit variance, they inject 2 full unit-variance noise dimensions into a 36-subject fit, costing **`-0.0134` on the 11 non-`sh_ob` tasks** on `s42` (`0.7390 -> 0.7256`) and causing `s1` to regress below its 128-D baseline.
2. **Is $k=6$ the right choice? What about $k=4$?**
   - **$k=6$ is too wide; $k=4$ (or $k=3$) is decisively better.**
   - Across all 5 frozen A3 checkpoints, $k=4$ (`99.70%` of pretrain subject variance) beats $k=6$ on **4 of 5 checkpoints** (and beats the 128-D baseline on **5 of 5 checkpoints**), raising the 3-seed (`s42, s0, s1`) mean from `0.7158` ($k=6$) to **`0.7265`** ($k=4$, **`+0.0170` over 128-D A3**), and raising the 11-task (ex-`sh_ob`) mean from `0.7267` ($k=6$) to **`0.7370`** ($k=4$, **`+0.0150` over 128-D A3**).
3. **Should we test on `s0`/`s1` checkpoints before committing?**
   - **Mandatory.** Evaluating `k=6` on `s42` alone masked the fact that `k=6` loses `-0.0072` on `s1` (`0.7076` vs `0.7148`). Multi-checkpoint evaluation across `{s42, s0, s1}` (with each checkpoint projecting onto its own pretrain-shard PCA) is the only way to catch `shanghai_split/obesity` fold luck before committing.
4. **The `0.020` seed SD is high — is the result stable?**
   - **At $k=6$, the `0.0199` probe-seed SD is driven by `shanghai_split/obesity` ($N=42, 4$ positives, task SD `0.169`), which swung probe seeds 0 and 9 to `0.756–0.757` and seeds 4 and 6 to `0.695–0.698`.**
   - Removing `PC5–6` ($k=4$) cuts the `shanghai_split/obesity` SD from `0.169` to `0.113`, reduces the 12-task seed SD from `0.0199` to `0.0165`, and increases the 11-task (non-`sh_ob`) mean on `s42` from `0.7256` to **`0.7390 ± 0.0150`**.

---

## 3. Recommended Next 3 Experiments (In Order)

### Experiment 1: Truncate to $k=4$ (`PC1..4` or `PC2..4`) and Evaluate Across All 3 Seeded A3 Checkpoints (`s42, s0, s1`)
- **What to change:**
  1. Fit pretrain-only top-4 PCA (`models/pca/a3_top4_<ckpt>.npz`, capturing `99.70%` of pretrain subject variance, stopping right at the spectral cliff before `PC5`).
  2. Also test dropping `PC1` (`PC2..4 + PhysioStats`, `11-D`), since `PC1` ($R^2 = 0.99$ with mean glucose) is collinear with `mean` in `PhysioStats`.
  3. Run the unmodified `eval_harness.py` across probe seeds `0–9` on all 3 seeded checkpoints (`a3_masktoken_s42`, `a3_masktoken_s0`, `a3_masktoken_s1`).
- **What to measure:**
  - 3-checkpoint mean paired $\Delta$ on the 12-task mean and on the **11-task mean excluding 4-positive `shanghai_split/obesity`**, plus `cgmacros/diabetes` recovery.
- **Falsification criterion:**
  - Falsified if the 3-checkpoint paired $\Delta$ is $< +0.010$ on the 11-task mean or fails to be positive on all 3 checkpoints (`3/3`). *(Note: our read-only preview above already confirms $k=4$ hits `0.7265` 12-task / `0.7370` 11-task across `s42, s0, s1`, positive in `3/3` checkpoints.)*

### Experiment 2: Fix the Coverage-Weighting Confounder via Prior-Shrunk Daily Functionals + De-Duplicated Functional Set
- **What to change:**
  1. Replace raw `feats * cov` (`model.py:249`, which shrinks sparse days toward `0 mg/dL` and multiplies subject means by wear rate $\bar{c}_s$) with **pretrain-prior shrinkage**:
     $$f^{\text{shrunk}}_{d} = \mu_{\text{pretrain}} + c_d\,(f_d - \mu_{\text{pretrain}})$$
     where $\mu_{\text{pretrain}}$ is the pretrain-shard coverage-weighted mean stored inside `models/pca/a3_top4.npz`. When a day has low coverage ($c_d \ll 1$), its functional deviation shrinks toward `0` after `StandardScaler`, rather than pulling a subject's glucose level toward `0 mg/dL`.
  2. Remove the exact linear dependency `pct<70 + pct 70-180 + pct>180 = 1` by dropping `pct 70-180` (keeping `pct<70` and `pct>180`), and replace `.max()` on `30-min |dG/dt|` with the **95th percentile of `30-min |dG/dt|`** so single-sample sensor spikes do not dominate.
- **What to measure:**
  - Condition number of the standardized subject feature matrix (target: $< 30$, down from `158–369`), `cgmacros/diabetes` PR-AUC (target: $\ge 0.785$), and 3-checkpoint 12-task / 11-task mean.
- **Falsification criterion:**
  - Falsified if prior-shrunk coverage weighting + de-duplication does not reduce condition number below `50` or fails to improve `cgmacros/diabetes` and the 3-checkpoint 11-task mean relative to raw `feats * cov`.

### Experiment 3: Subspace-Orthogonalized Residual PCs (`Gram-Schmidt PC2..4` Orthogonal to PhysioStats on Pretrain Shards)
- **What to change:**
  - On the 4 pretraining shards (`3,057` days, unsupervised, zero eval leakage), fit a linear regression from the glycemic functionals $F_{\text{pretrain}}$ to the 128-D A3 embeddings $Z_{\text{pretrain}}$:
    $$Z_{\text{res}} = (Z_{\text{pretrain}} - \mu_Z) - (F_{\text{pretrain}} - \mu_F)\,W_{\text{orth}}$$
    and extract the top $k=3$ principal components of the **residual** $Z_{\text{res}}$.
  - Inside `encode()`, compute `f = compute_glycemic_functionals(values, mask)`, residualize `emb_128` against `f` using the pretrain-fitted $W_{\text{orth}}$, project onto the top-3 residual PCs, and concatenate `[res_pca_3, f]`.
- **Why this tests the core hypothesis:**
  - It guarantees that the explicit functionals carry 100% of the level/TIR burden signal (preventing `PC1..k` from competing with or diluting `mean` on `cgmacros/diabetes`), while the 3 residual PCs carry **purely orthogonal neural trajectory information** that the handcrafted functionals cannot express.
- **Falsification criterion:**
  - Falsified if orthogonalized `[res_pca_3 + PhysioStats]` fails to beat `PhysioStats` alone on `cgmacros/obesity` and `cgmacros/hyperlipidemia`, or fails to improve `cgmacros/diabetes` by $\ge +0.020$ over un-orthogonalized `A3-TopK + PhysioStats`.
