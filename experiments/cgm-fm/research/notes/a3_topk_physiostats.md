# A3-TopK + PhysioStats (`a3_topk_physiostats`, 14-D Readout on `a3_masktoken_s42`)

Date: 2026-10-18. Checkpoint: `models/checkpoints/a3_masktoken_s42/best.pt` (frozen, no retraining). PCA file: `models/pca/a3_top6.npz`. Evaluated across probe seeds `0–9` with unmodified `scripts/eval_harness.py`. No commit or push.

## Headline Result

- **12-task mean PR-AUC (`A3-Top6 + 8 PhysioStats`, 14-D):** **`0.722 ± 0.020`** (`0.722114 ± 0.019911`)
  - **`+0.016`** (`+0.015697`) vs A3 3-checkpoint reference mean **`0.706`** (`0.706406`)
  - **`+0.013`** (`+0.013136 ± 0.022221` paired across probe seeds `0–9`, positive in **8/10** probe seeds) vs matched-checkpoint 128-D `a3_masktoken_s42` **`0.709`** (`0.708978 ± 0.010998`)
  - **`+0.054`** vs the 6-D handcrafted control **`0.668`** (`0.667761 ± 0.010491`)
- **9 non-Shanghai tasks (`cgmacros + hall`):** **`0.723 ± 0.021`** (`0.722601` vs `a3_masktoken_s42` `0.719143`, **`+0.0035`**; control `0.701609`)
- **3 Shanghai split tasks (`shanghai_split`):** **`0.721 ± 0.058`** (`0.720651` vs `a3_masktoken_s42` `0.678481`, **`+0.0422`**, and vs A3 3-ckpt mean `0.6357`, **`+0.0850`**; control `0.566220`)
- **Wins vs control (by seed-mean):** **`8/12` tasks** (up from `7/12` for 128-D `a3_masktoken_s42`; per-seed range `6–9`).

---

## 1. Pretrain PCA Verification (`models/pca/a3_top6.npz`)

All 3,057 days (`266` subjects) from the 4 pretraining shards (`big_ideas_lab`, `colas_2019`, `azt1d`, `manchester`) were encoded into 128-D via `a3_masktoken_s42/best.pt` (`encode(..., pca_path=None)`) and centered to fit SVD/PCA:

| Component | Pretrain Day-Level Variance Share ($N=3,057$) | Cumulative Day-Level Variance | Cumulative Pretrain Subject-Level Variance ($N=266$) |
|---|---:|---:|---:|
| **PC1** | `87.5649%` | `87.5649%` | `95.7805%` |
| **PC2** | `8.2023%` | `95.7672%` | `99.1892%` |
| **PC3** | `1.6425%` | `97.4097%` | `99.4912%` |
| **PC4** | `1.2091%` | `98.6188%` | `99.6987%` |
| **PC5** | `0.3435%` | `98.9623%` | `99.7341%` |
| **PC6** | `0.2064%` | **`99.1687%`** | **`99.7619%`** |

- The saved top-6 components (`models/pca/a3_top6.npz`, shape `(6, 128)`) capture **`99.7619%` (`>99.5%`) of pretrain subject-level variance** and **`99.1687%` of pretrain day-level variance**, while discarding the remaining 122 near-zero-variance dimensions (`0.24%` of subject variance) that `StandardScaler` previously amplified to unit variance.

---

## 2. Implementation in `src/cgmfm/model.py`

In [`src/cgmfm/model.py`](src/cgmfm/model.py):
1. `GlucoFMStyleJEPA.__init__` accepts `pca_path: str | Path | None = DEFAULT_PCA_PATH` (defaulting to `models/pca/a3_top6.npz`) without altering `self.model_config` or `state_dict` keys.
2. `GlucoFMStyleJEPA.encode(values, mask, pca_path=...)`:
   - Computes the 128-D mean-pooled target-encoder representation `emb_128 = ctx.mean(dim=1)`.
   - Projects to 6-D via `(emb_128 - pca_mean) @ pca_components.T`.
   - Calls `compute_glycemic_functionals(values, mask)` on `v_mgdl = values * 40.0 + 120.0` to compute 8 mask-aware daily functionals:
     1. `mean`: observed daily mean glucose (mg/dL)
     2. `SD`: observed daily standard deviation (mg/dL)
     3. `CV`: `SD / max(mean, 1e-3)`
     4. `pct<70`: fraction of observed readings $< 70$ mg/dL
     5. `pct 70-180`: fraction of observed readings in $[70, 180]$ mg/dL
     6. `pct>180`: fraction of observed readings $> 180$ mg/dL
     7. `max 30-min |dG/dt|`: $\max_t |G_{t+6} - G_t| / 30.0$ (mg/dL/min) across 6-step (30-min) intervals where both endpoints are observed
     8. `nocturnal (00-06h) mean`: mean over observed readings in the first 72 steps (`00:00–06:00`), falling back to daily `mean` if `00:00–06:00` is unobserved
   - Multiplies each day's 8-D functional vector by that day's observed coverage `cov = n_obs / 288.0` so sparse partial wear days are down-weighted when `eval_harness.embed_subjects()` averages across a subject's days.
   - Concatenates `[pca_proj (6-D), functionals_weighted (8-D)]` $\to$ **`14-D`**.

---

## 3. Evaluation Results (12 Tasks, Probe Seeds 0–9)

### 3.1 Per-Task PR-AUC Table (Mean ± SD Across Probe Seeds 0–9)

| Cohort | Task | $N$ ($N_+$) | $k$ | A3 3-Ckpt Ref | A3 s42 (128-D) | **Top6 + PhysioStats (14-D)** | $\Delta$ vs A3 Ref | $\Delta$ vs A3 s42 | Control (6-D) | Beats Control? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cgmacros` | `diabetes` | 45 (14) | 5 | `0.776` | `0.768 ± 0.043` | `0.745 ± 0.037` | `-0.031` | `-0.023` | `0.840 ± 0.041` | no |
| `cgmacros` | `insulin_resistance` | 45 (32) | 5 | `0.956` | `0.957 ± 0.011` | `0.948 ± 0.017` | `-0.008` | `-0.009` | `0.932 ± 0.013` | **yes** |
| `cgmacros` | `hyperlipidemia` | 45 (23) | 5 | `0.649` | `0.583 ± 0.038` | `0.640 ± 0.033` | `-0.009` | **`+0.057`** | `0.576 ± 0.043` | **yes** |
| `cgmacros` | `obesity` | 45 (23) | 5 | `0.871` | `0.864 ± 0.035` | `0.852 ± 0.034` | `-0.019` | `-0.012` | `0.701 ± 0.034` | **yes** |
| `shanghai_split` | `hypoglycemia` | 42 (13) | 5 | `0.668` | `0.711 ± 0.052` | **`0.754 ± 0.049`** | **`+0.086`** | **`+0.044`** | `0.728 ± 0.034` | **yes (flipped)** |
| `shanghai_split` | `hyperlipidemia` | 37 (17) | 5 | `0.729` | `0.731 ± 0.045` | `0.724 ± 0.026` | `-0.005` | `-0.006` | `0.764 ± 0.044` | no |
| `shanghai_split` | `obesity` | 42 (4) | 4 | `0.510` | `0.594 ± 0.100` | **`0.683 ± 0.169`** | **`+0.173`** | **`+0.089`** | `0.206 ± 0.041` | **yes** |
| `hall` | `diabetes` | 57 (19) | 5 | `0.698` | `0.682 ± 0.049` | **`0.715 ± 0.029`** | **`+0.017`** | **`+0.033`** | `0.696 ± 0.037` | **yes** |
| `hall` | `glucotype_severe` | 57 (22) | 5 | `0.995` | `0.994 ± 0.005` | `0.987 ± 0.005` | `-0.008` | `-0.007` | `0.990 ± 0.009` | no |
| `hall` | `insulin_resistance` | 42 (20) | 5 | `0.731` | `0.747 ± 0.025` | **`0.770 ± 0.041`** | **`+0.039`** | **`+0.022`** | `0.767 ± 0.027` | **yes (flipped)** |
| `hall` | `hyperlipidemia` | 56 (20) | 5 | `0.504` | `0.501 ± 0.060` | `0.468 ± 0.054` | `-0.036` | `-0.033` | `0.469 ± 0.025` | no |
| `hall` | `obesity` | 57 (8) | 5 | `0.390` | `0.377 ± 0.064` | `0.379 ± 0.086` | `-0.011` | `+0.002` | `0.344 ± 0.063` | **yes** |
| **All 12 tasks** | **mean** | — | — | **`0.706`** | **`0.709 ± 0.011`** | **`0.722 ± 0.020`** | **`+0.016`** | **`+0.013`** | **`0.668 ± 0.010`** | **`8/12`** |
| **9 Non-Shanghai** | **mean** | — | — | **`0.730`** | **`0.719 ± 0.009`** | **`0.723 ± 0.021`** | **`-0.007`** | **`+0.003`** | **`0.702 ± 0.012`** | **`6/9`** |
| **3 Shanghai Split** | **mean** | — | — | **`0.636`** | **`0.678 ± 0.025`** | **`0.721 ± 0.058`** | **`+0.085`** | **`+0.042`** | **`0.566 ± 0.024`** | **`2/3`** |

### 3.2 Which of the 4 Trailing Tasks Improved?

In the A3 baseline (`shanghai_split_baseline.md`), A3 trailed the 6-D handcrafted control on 4 of the 12 tasks. Under the 14-D `A3-Top6 + PhysioStats` representation:

1. **`shanghai_split / hypoglycemia` (IMPROVED & FLIPPED TO BEAT CONTROL):**
   - Rose from `0.668` (A3 ref) / `0.711` (`a3_masktoken_s42`) to **`0.754 ± 0.049`** (**`+0.086`** vs A3 ref, **`+0.044`** vs `s42`), decisively beating the `0.728` control (`+0.026`). Explicit `pct<70`, `CV`, and `nocturnal (00-06h) mean` directly expose nocturnal/fasting hypoglycemic burden without being drowned out by 120 noise dimensions.
2. **`hall / insulin_resistance` (IMPROVED & FLIPPED TO BEAT CONTROL):**
   - Rose from `0.731` (A3 ref) / `0.747` (`a3_masktoken_s42`) to **`0.770 ± 0.041`** (**`+0.039`** vs A3 ref, **`+0.022`** vs `s42`), overtaking the `0.767` control. Here `max 30-min |dG/dt|` and `nocturnal mean` complement the top-6 A3 PCs to separate `SSPG >= 120`.
3. **`shanghai_split / hyperlipidemia` (UNCHANGED / SLIGHT DIP):**
   - Scored `0.724 ± 0.026` vs `0.729` (A3 ref) / `0.731` (`s42`) and `0.764` (control), narrowing probe-seed SD (`0.045 -> 0.026`) but remaining `-0.040` below the 6-D control.
4. **`cgmacros / diabetes` (DID NOT IMPROVE; `hall / diabetes` IMPROVED `+0.033` vs `s42`):**
   - While **`hall / diabetes` jumped from `0.682` (`s42`) / `0.698` (A3 ref) to `0.715 ± 0.029`** (beating the `0.696` control by `+0.019`), `cgmacros / diabetes` scored `0.745 ± 0.037` vs `0.768` (`s42`) and `0.840` (control).
   - **Why `cgmacros / diabetes` stayed at `0.745` while the 8 functionals alone score `0.814`:** In our ablation check, the 8 coverage-weighted functionals *alone* score `0.814` on `cgmacros/diabetes`, and `pca_6` *alone* scores `0.726`. Because `PC1`, `mean`, `pct>180`, and `nocturnal_mean` all encode glycemic level, while `PC2–6`, `SD`, `CV`, and `max_dg_dt` add 9 non-level degrees of freedom (`14-D` vs `6-D` control on 36 training subjects at $C=1$), the unregularized non-level features still add variance on CGMacros' 14-positive diabetes split — pointing directly to testing $k=4$ or orthogonalizing `PC1–k` against the functionals next.

Additionally, among tasks already beating control, `cgmacros / hyperlipidemia` recovered from `a3_masktoken_s42`'s seed dip (`0.583 -> 0.640`, **`+0.057`**) and `shanghai_split / obesity` rose from `0.594` (`0.510` A3 ref) to **`0.683`** (**`+0.089`** vs `s42`, **`+0.173`** vs A3 ref).

### 3.3 Per-Seed 12-Task Mean (`a3_topk_physiostats` vs `a3_masktoken_s42`)

| Probe Seed | `a3_masktoken_s42` (128-D) | `A3-Top6 + PhysioStats` (14-D) | Paired $\Delta$ | Control (6-D) | Wins vs Control |
|---:|---:|---:|---:|---:|---:|
| 0 | `0.707583` | `0.756178` | `+0.048595` | `0.684060` | `7/12` |
| 1 | `0.715345` | `0.713382` | `-0.001963` | `0.674205` | `7/12` |
| 2 | `0.698494` | `0.724782` | `+0.026288` | `0.649576` | `9/12` |
| 3 | `0.709091` | `0.722379` | `+0.013288` | `0.666617` | `8/12` |
| 4 | `0.684892` | `0.694513` | `+0.009621` | `0.654506` | `6/12` |
| 5 | `0.711664` | `0.718316` | `+0.006652` | `0.665149` | `7/12` |
| 6 | `0.726815` | `0.698170` | `-0.028645` | `0.667064` | `7/12` |
| 7 | `0.721066` | `0.725007` | `+0.003942` | `0.684597` | `9/12` |
| 8 | `0.706882` | `0.711067` | `+0.004185` | `0.667443` | `6/12` |
| 9 | `0.707946` | `0.757340` | `+0.049395` | `0.664392` | `8/12` |
| **Mean ± SD** | **`0.708978 ± 0.010998`** | **`0.722114 ± 0.019911`** | **`+0.013136 ± 0.022221`** | **`0.667761 ± 0.010491`** | **`8/12` (seed-mean)** |

---

## 4. Reproduction and Artifacts

```bash
# Evaluate across probe seeds 0-9
for s in 0 1 2 3 4 5 6 7 8 9; do
  .venv/bin/python -u scripts/eval_harness.py \
    --checkpoint models/checkpoints/a3_masktoken_s42/best.pt \
    --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
    --cohorts cgmacros shanghai_split hall \
    --seed $s \
    --device mps \
    --out models/eval/a3_topk_physiostats/a3_topk_physiostats_s42_seed${s}.md \
    --json-out models/eval/a3_topk_physiostats/a3_topk_physiostats_s42_seed${s}.json
done
```

| Artifact | SHA-256 |
|---|---|
| `models/pca/a3_top6.npz` | `4823ef9b578ada442a945d8e4cd7f1536ab05424425a0777aa84420cf5782af4` |
| `src/cgmfm/model.py` | `749b385a86283d581b1e2a8209703330d24bdd8c1358d483af83ad93a9b34349` |
| `models/checkpoints/a3_masktoken_s42/best.pt` | `785a2b29ba468927e0f33737673939846203b8a5b613bf06965bfca88f3f81a3` |
| `scripts/eval_harness.py` | `ac3864c172a361689c41b5d761a164c8aa39254f9c99992dba65f00943a99ce6` |
