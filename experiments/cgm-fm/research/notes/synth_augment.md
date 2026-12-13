# Clean Synthetic Augmentation on A3 (`synthetic_v3_clean`, Paired Seeds 42, 0, 1)

Date: 2026-10-18. Branch: `exp/synth-augment` (`HEAD` `7005b42`). No commit or push.

## Headline Result & Honest Verdict

- **Mean paired delta across 3 seed pairs (`A3+synthetic` minus `A3`, seeds `42, 0, 1`, probe seeds `0–9` per checkpoint):**
  - **12-task mean PR-AUC:** **`-0.0033`** (pair SD `0.0115`, SE `0.0067`, 95% CI `[-0.0320, +0.0253]`, two-sided paired $t = -0.50$, $p = 0.666$; `1/3` seed pairs positive).
  - **9 non-Shanghai tasks:** **`-0.0064`** (pair SD `0.0186`, SE `0.0107`, 95% CI `[-0.0526, +0.0398]`, $t = -0.60$, $p = 0.611$; `1/3` positive).
  - **3 Shanghai split tasks:** **`+0.0059`** (pair SD `0.0155`, SE `0.0090`, 95% CI `[-0.0327, +0.0444]`, $t = +0.65$, $p = 0.581$; `2/3` positive).
- **Per-pair 12-task paired deltas (`a3_synth_s<k>` minus `a3_masktoken_s<k>`, mean ± SD over probe seeds `0–9`):**
  - **Seed 42:** **`-0.002 ± 0.006`** (`-0.002301`: `0.706677` vs `0.708978`)
  - **Seed 0:** **`+0.008 ± 0.011`** (`+0.007641`: `0.712562` vs `0.704921`)
  - **Seed 1:** **`-0.015 ± 0.011`** (`-0.015365`: `0.699468` vs `0.714832`)
- **3-seed arm means:** A3 baseline **`0.710`** (`0.709577`) vs A3+synthetic **`0.706`** (`0.706236`), vs handcrafted 6-feature control **`0.668`** (`0.667761`).

**Verdict — Null result (`-0.0033 ± 0.0067` SE):**
When both flaws of the earlier synthetic iterations (`v5–v8`) are removed — (1) templates and noise parameters are calibrated strictly from the 4 unlabeled pretraining shards with zero diagnosis, phenotype, or clinical label inputs, and (2) evaluation runs on the disjoint 3-cohort / 12-task benchmark with paired training seeds (`42, 0, 1`) and 10 probe seeds (`0–9`) — synthetic CGM augmentation provides **no downstream representation gain** over the 4 real pretraining shards (`-0.0033` on 12 tasks, `-0.0064` on the 9 non-Shanghai tasks). The apparent gains reported in Iterations 6–9 (`v5–v8`, `+0.010` to `+0.025` on the 7-task / 2-cohort table) were artifacts of eval-cohort/label leakage into template construction and circular evaluation on the same cohorts from which the synthetic parameters were derived, compounded by unseeded single-run variance (`~0.010–0.015`).

---

## 1. Contamination Audit of Prior Synthetic Work (`v5–v8` and `synthetic_v2`)

### Flaw 1: Label and Evaluation-Cohort Leakage into Synthetic Templates

1. **Iterations 6–7 (`baseline_v5_synthetic`, `baseline_v6_synthetic_120ep`, commit `88ff145`, `synthetic_v1.npz` / seed-123 `synthetic_v2.npz`):**
   - `build_reference_pools()` in `scripts/generate_synthetic_cohort.py` directly loaded the **held-out evaluation shards** `data/processed/cgmacros.npz` and `data/processed/shanghai.npz`.
   - It read CGMacros' downstream evaluation label file (`data/raw/cgmacros/CGMacros_dates/CGMacros/bio.csv`), split CGMacros subjects by the exact evaluation threshold `A1c PDL (Lab) >= 6.5` (diabetic pool) vs `< 5.7` (healthy pool), placed all `shanghai.npz` subjects into the diabetic pool, and read `big_ideas_lab/Demographics.csv` (`HbA1c < 5.7`) for the healthy pool.
   - It also executed `load_cgmacros_labels()` to bootstrap-sample the 4 CGMacros evaluation task labels (`diabetes`, `insulin_resistance`, `hyperlipidemia`, `obesity`) onto synthetic subjects.
2. **Iterations 8–9 (`baseline_v7_synthetic_v3`, `baseline_v8_synthetic_v4`, commit `1912641`, `synthetic_v3.npz` / `synthetic_v4.npz`):**
   - In addition to the eval-cohort templates above, `generate_synthetic_cohort.py` measured subject-level residual glucose SD ratios directly on CGMacros' downstream evaluation labels `HOMA-IR >= 2.5` (`IR_VARIABILITY_RATIO = 1.41`, `IR_MEAL_SPIKE_SCALE = 1.25`) and `BMI >= 30` (`OBESITY_VARIABILITY_RATIO = 1.14`) and multiplied the synthetic meal spikes and noise SD by those label-derived constants for synthetic subjects assigned positive `insulin_resistance` or `obesity` labels.
3. **Iteration 18 (`synthetic_v2.npz`, commit `efde5df`):**
   - Removed `cgmacros.npz` and `shanghai.npz` from `build_reference_pools()`, but **still conditioned synthetic template construction on cohort diagnosis and external clinical label files**:
     - Used cohort-level T1D diagnosis identity (`azt1d.npz` + `manchester.npz`) to define a 50% `diabetic` template pool (`mean = 143.9 mg/dL`, `residual_std = 52.3`).
     - Read `data/raw/big_ideas_lab/Demographics.csv` and `data/raw/colas_2019/extracted/S1/clinical_data.txt` to filter `big_ideas_lab` and `colas_2019` strictly to subjects with `HbA1c < 5.7` (and checked `data/raw/manchester/UoMBMI.csv`), discarding 215 of 358 subject-days in `big_ideas_lab + colas_2019` to construct an artificially pure 50% normoglycemic `healthy` pool (`mean = 100.3 mg/dL`, `residual_std = 17.8`).
   - Thus, even `efde5df` injected external clinical label stratification (T1D diagnosis vs `HbA1c < 5.7` normoglycemia at a 50/50 mixture) that is not available to an unlabeled self-supervised pretraining pipeline.

### Flaw 2: Circular Evaluation

- Iterations 6–9 (`v5–v8`) were evaluated exclusively on the 7-task / 2-cohort table (`CGMacros` 4 tasks + `Shanghai` 3 tasks) — the exact same cohorts and clinical phenotype thresholds (`A1c >= 6.5`, `HOMA-IR >= 2.5`, `BMI >= 30`) from which the synthetic templates and variability multipliers were estimated.
- When `Hall` (5 tasks, 57 subjects) was added as an uncalibrated third evaluation cohort in Iteration 11 (`baseline_v10_hallheldout_synthetic`), the 12-task mean dropped below the non-synthetic baseline (`0.642` vs `0.646`), exposing that the 2-cohort synthetic gains did not generalize outside the calibrated cohorts.

---

## 2. Clean Synthetic Design (`synthetic_v3_clean`) and Verification

### How Flaw 1 Was Fixed (Label-Free Unlabeled Pool Calibration)

`scripts/generate_synthetic_cohort.py` was rewritten so that synthetic generation uses **only** the unlabeled hourly glucose tensors from the 4 pretraining shards (`data/processed/{azt1d,big_ideas_lab,colas_2019,manchester}.npz`):

1. **Single unlabeled reference pool (`build_unlabeled_pool`):**
   - Loads all 266 subjects / 3,057 subject-days across `azt1d.npz` (`25` subjects, `579` days), `big_ideas_lab.npz` (`16` subjects, `115` days), `colas_2019.npz` (`202` subjects, `243` days), and `manchester.npz` (`23` subjects, `2,120` days) into a single pooled unlabeled array `(3057, 24)`.
   - **Zero external files** (`bio.csv`, `Demographics.csv`, `clinical_data.txt`, `UoMBMI.csv`) are read.
   - **Zero clinical/phenotype filters** (no HbA1c, HOMA-IR, BMI, or T1D vs non-T1D cohort splits) are applied, and no synthetic subject labels are sampled or stored.
2. **Empirical unlabeled calibration (`calibrate_pool`):**
   - From the pooled 3,057 unlabeled pretraining days, `calibrate_pool()` computes:
     - Pooled hourly mean profile `hourly_mean[24]` and hourly SD `hourly_std[24]`
     - Pooled scalar mean (`141.1 mg/dL`)
     - Per-day mean glucose SD (`baseline_std = 21.18 mg/dL`, clipped above `5.0`)
     - Residual SD after subtracting each day's mean and circadian deviation (`residual_std = 50.12 mg/dL`, clipped above `5.0`)
     - Empirical missingness rate (`missing_rate = 0.1948`)
3. **Day synthesis (`synthesize_day`):**
   - For each of `300` synthetic subjects ($\times 10$ days = `3,000` subject-days, `seed=42`), a subject baseline offset $\sim \mathcal{N}(0, \text{baseline\_std})$ is drawn once per subject, and each day combines the pooled circadian template (with jittered amplitude $\sim \text{Uniform}(0.75, 1.35)$ and phase shift $\in \{-1, 0, +1\}$ h), three Gaussian postprandial meal excursions (breakfast `[6.5, 9.5]`, lunch `[11.5, 14.5]`, dinner `[17.5, 21.0]` h, height scaled by `residual_std`), an AR(1) residual process ($\rho = 0.70$, stationary SD $0.45 \times \text{residual\_std}$), and 2-hour dropout blocks matching the empirical `19.48%` missingness rate, clipped to `[40, 400] mg/dL`.
   - Output shard: `data/processed/synthetic_v3_clean.npz` (`300` subjects, `3,000` days, `57,960` observed hours; empirical generated mean `162.8 mg/dL`, SD `48.2 mg/dL`, range `[40.0, 400.0] mg/dL`).

### How Flaw 2 Was Fixed and Verified

1. **Strict pretraining/evaluation disjointness (`check_no_pretrain_overlap`):**
   - `data/processed/synthetic_v3_clean.npz` embeds `provenance` metadata recording `source_shards: ["azt1d.npz", "big_ideas_lab.npz", "colas_2019.npz", "manchester.npz"]`, `label_free: true`, and `generator_sha256: 687e5bc038c23e37e197508785f9f11d19b17896b3db69d47faf9696c5aaf2ea` (matching `scripts/generate_synthetic_cohort.py` on disk).
   - Every `eval_harness.py` invocation verifies:
     - Zero subject-ID overlap between all pretrain shards (`566` subjects in A3+synthetic; `266` in A3) and the 3 evaluation cohorts (`cgmacros` 45, `shanghai_split` 42, `hall` 57).
     - `synthetic_v3_clean.npz` provenance contains no evaluation shard and matches `scripts/generate_synthetic_cohort.py` SHA-256.
2. **Paired seed control (`seeds 42, 0, 1` $\times$ probe seeds `0–9`):**
   - Each training seed $s \in \{42, 0, 1\}$ is trained in a matched pair:
     - **A3 arm (`a3_masktoken_s<s>`):** 4 real shards (`3,057` days), `--seed <s>`.
     - **A3+synthetic arm (`a3_synth_s<s>`):** 4 real shards + `synthetic_v3_clean.npz` (`6,057` days), `--seed <s>`.
   - Both arms are evaluated with the unmodified `scripts/eval_harness.py` across all 10 CV probe seeds (`0–9`) on the full 12-task / 3-cohort benchmark (`cgmacros`, `shanghai_split`, `hall`).

---

## 3. Training Runs Summary

All models use the pure A3 architecture (`625,536` trainable parameters; `404,224` online encoder parameters; 3 layers, $d=128$, 4 heads, FF $256$, mask-token + hour + stream identity preserved in `embed_tokens`) and identical hyperparameters: `150` epochs, `batch_size=128` (`drop_last=True`), AdamW `lr=1e-4`, `weight_decay=1e-2`, `ema_momentum=0.997`, `--vicreg-var-weight 0 --vicreg-cov-weight 0`, `--device mps`.

| Run | Arm | Seed | Shards | Days | Steps / Ep | Total Steps | Best Epoch | Best Loss (`mcr` / `td`) | Epoch 149 Loss (`mcr` / `td`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `a3_masktoken_s42` | A3 | 42 | 4 | 3,057 | 23 | 3,450 | 149 | `0.0366` (`0.0199` / `0.0166`) | `0.0366` (`0.0199` / `0.0166`) |
| `a3_synth_s42` | A3+Synth | 42 | 5 | 6,057 | 47 | 7,050 | 71 | `0.0477` (`0.0263` / `0.0214`) | `0.0915` (`0.0544` / `0.0371`) |
| `a3_masktoken_s0` | A3 | 0 | 4 | 3,057 | 23 | 3,450 | 148 | `0.0382` (`0.0203` / `0.0180`) | `0.0383` (`0.0203` / `0.0180`) |
| `a3_synth_s0` | A3+Synth | 0 | 5 | 6,057 | 47 | 7,050 | 63 | `0.0511` (`0.0276` / `0.0235`) | `0.0819` (`0.0484` / `0.0335`) |
| `a3_masktoken_s1` | A3 | 1 | 4 | 3,057 | 23 | 3,450 | 149 | `0.0376` (`0.0198` / `0.0178`) | `0.0376` (`0.0198` / `0.0178`) |
| `a3_synth_s1` | A3+Synth | 1 | 5 | 6,057 | 47 | 7,050 | 79 | `0.0509` (`0.0279` / `0.0230`) | `0.1179` (`0.0704` / `0.0475`) |

*Note on training dynamics:* Consistent with `research/notes/architecture-diagnosis.md` §1.6, doubling the corpus from `3,057` to `6,057` days doubles steps per epoch (`23 -> 47`) while holding per-step EMA momentum fixed at `0.997`. As a result, all three `a3_synth_s*` runs reach their minimum training loss at epochs `63–79` (`3,008–3,760` optimizer steps — matching the `3,450` total steps of a 150-epoch 4-shard run) before training loss rebounds in the second half of training. Evaluating `best.pt` selects the checkpoint at this loss minimum.

---

## 4. Per-Checkpoint and Paired Delta Results (Seeds 42, 0, 1; Probe Seeds 0–9)

### 4.1 Per-Checkpoint Summary (Mean ± SD Across Probe Seeds 0–9)

| Checkpoint | Arm | Train Seed | 12-Task Mean ± SD | 9 Non-Shanghai Mean ± SD | 3 Shanghai Mean ± SD | Tasks > Control (of 12) |
|---|---|---:|---:|---:|---:|---:|
| `a3_masktoken_s42` | A3 | 42 | `0.709 ± 0.011` (`0.708978`) | `0.719 ± 0.009` (`0.719236`) | `0.678 ± 0.025` (`0.678201`) | `7/12` (seed range `5–9`) |
| `a3_synth_s42` | A3+Synth | 42 | `0.707 ± 0.011` (`0.706677`) | `0.709 ± 0.016` (`0.709349`) | `0.699 ± 0.038` (`0.698657`) | `6/12` (seed range `4–10`) |
| `a3_masktoken_s0` | A3 | 0 | `0.705 ± 0.014` (`0.704921`) | `0.725 ± 0.011` (`0.724521`) | `0.646 ± 0.048` (`0.646121`) | `8/12` (seed range `5–11`) |
| `a3_synth_s0` | A3+Synth | 0 | `0.713 ± 0.011` (`0.712562`) | `0.738 ± 0.010` (`0.738194`) | `0.636 ± 0.040` (`0.635666`) | `9/12` (seed range `6–10`) |
| `a3_masktoken_s1` | A3 | 1 | `0.715 ± 0.018` (`0.714832`) | `0.732 ± 0.016` (`0.731741`) | `0.664 ± 0.041` (`0.664104`) | `7/12` (seed range `5–9`) |
| `a3_synth_s1` | A3+Synth | 1 | `0.699 ± 0.017` (`0.699468`) | `0.709 ± 0.019` (`0.708736`) | `0.672 ± 0.018` (`0.671662`) | `6/12` (seed range `3–9`) |
| **A3 3-seed mean** | **A3** | **42, 0, 1** | **`0.710` (`0.709577`)** | **`0.725` (`0.725166`)** | **`0.663` (`0.662809`)** | **`7/12`** |
| **A3+Synth 3-seed mean** | **A3+Synth** | **42, 0, 1** | **`0.706` (`0.706236`)** | **`0.719` (`0.718760`)** | **`0.669` (`0.668662`)** | **`7/12`** |
| **Handcrafted control** | **Control** | — | **`0.668 ± 0.010` (`0.667761`)** | **`0.702 ± 0.012` (`0.701609`)** | **`0.566 ± 0.024` (`0.566220`)** | — |

### 4.2 Paired Deltas Per Seed Pair (`A3+synthetic` Minus `A3`, Same Training Seed)

| Seed Pair | A3 12-Task | A3+Synth 12-Task | Paired $\Delta$ (12-Task) | Paired $\Delta$ (9 Non-Shanghai) | Paired $\Delta$ (3 Shanghai) |
|---|---:|---:|---:|---:|---:|
| **Seed 42** (`s42`) | `0.708978` | `0.706677` | **`-0.002301 ± 0.006435`** | `-0.009887 ± 0.011750` | `+0.020456 ± 0.043652` |
| **Seed 0** (`s0`) | `0.704921` | `0.712562` | **`+0.007641 ± 0.010539`** | `+0.013673 ± 0.010073` | `-0.010455 ± 0.030972` |
| **Seed 1** (`s1`) | `0.714832` | `0.699468` | **`-0.015365 ± 0.010818`** | `-0.023005 ± 0.012633` | `+0.007557 ± 0.035280` |
| **3-Pair Mean** | **`0.709577`** | **`0.706236`** | **`-0.003341`** | **`-0.006406`** | **`+0.005853`** |
| **Between-Pair SD / SE** | `0.004988` / `0.002880` | `0.006553` / `0.003784` | **SD `0.011538` / SE `0.006661`** | SD `0.018585` / SE `0.010730` | SD `0.015526` / SE `0.008964` |
| **95% CI ($df=2$) / $p$-value** | — | — | **`[-0.0320, +0.0253]` ($p=0.666$)** | `[-0.0526, +0.0398]` ($p=0.611$) | `[-0.0327, +0.0444]` ($p=0.581$) |

### 4.3 Per-Task Paired Breakdown Across All 3 Seed Pairs

| Cohort | Task | $N$ | Control | A3 Mean | A3+Synth Mean | Paired $\Delta$ (`Synth - A3`) | Pair SE | Per-Pair $\Delta$ (`s42`, `s0`, `s1`) | Pairs $> 0$ |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `cgmacros` | `diabetes` | 45 | `0.840` | `0.807` | `0.822` | `+0.014` | `0.015` | `+0.021`, `+0.035`, `-0.014` | `2/3` |
| `cgmacros` | `insulin_resistance` | 45 | `0.932` | `0.943` | `0.938` | `-0.005` | `0.005` | `-0.003`, `+0.002`, `-0.014` | `1/3` |
| `cgmacros` | `hyperlipidemia` | 45 | `0.576` | `0.611` | `0.599` | `-0.012` | `0.012` | `+0.007`, `-0.009`, `-0.034` | `1/3` |
| `cgmacros` | `obesity` | 45 | `0.701` | `0.852` | `0.844` | `-0.008` | `0.009` | `-0.014`, `+0.010`, `-0.021` | `1/3` |
| `shanghai_split` | `hypoglycemia` | 42 | `0.728` | `0.691` | `0.652` | `-0.039` | `0.025` | `-0.009`, `-0.088`, `-0.019` | `0/3` |
| `shanghai_split` | `hyperlipidemia` | 37 | `0.764` | `0.725` | `0.768` | `+0.043` | `0.023` | `+0.054`, `+0.000`, `+0.076` | `3/3` |
| `shanghai_split` | `obesity` | 42 | `0.206` | `0.573` | `0.586` | `+0.013` | `0.030` | `+0.016`, `+0.056`, `-0.045` | `2/3` |
| `hall` | `diabetes` | 57 | `0.696` | `0.714` | `0.685` | `-0.029` | `0.016` | `-0.059`, `-0.006`, `-0.023` | `0/3` |
| `hall` | `glucotype_severe` | 57 | `0.990` | `0.996` | `0.995` | `-0.001` | `0.000` | `-0.001`, `+0.000`, `-0.002` | `0/3` |
| `hall` | `insulin_resistance` | 42 | `0.767` | `0.732` | `0.720` | `-0.012` | `0.022` | `-0.011`, `+0.025`, `-0.051` | `1/3` |
| `hall` | `hyperlipidemia` | 56 | `0.469` | `0.481` | `0.502` | `+0.021` | `0.018` | `+0.035`, `+0.041`, `-0.015` | `2/3` |
| `hall` | `obesity` | 57 | `0.344` | `0.389` | `0.365` | `-0.024` | `0.026` | `-0.063`, `+0.026`, `-0.034` | `1/3` |
| **All 12 tasks** | **mean** | — | **`0.668`** | **`0.710`** | **`0.706`** | **`-0.003`** | **`0.007`** | **`-0.002`, `+0.008`, `-0.015`** | **`1/3`** |

---

## 5. Reproduction Commands and Artifact Hashes

### 5.1 Generate Label-Free Synthetic Shard (`synthetic_v3_clean.npz`)

```bash
.venv/bin/python -u scripts/generate_synthetic_cohort.py \
  --out data/processed/synthetic_v3_clean.npz \
  --n-subjects 300 \
  --days-per-subject 10 \
  --seed 42
```

### 5.2 Paired Pretraining (`s in {42, 0, 1}`)

```bash
# A3 baseline arm (4 real shards)
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name a3_masktoken_s<s> \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --ema-momentum 0.997 \
  --vicreg-var-weight 0 \
  --vicreg-cov-weight 0 \
  --num-workers 0 \
  --log-every 50 \
  --device mps \
  --seed <s>

# A3 + clean synthetic arm (4 real shards + synthetic_v3_clean.npz)
.venv/bin/python -u scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz data/processed/azt1d.npz data/processed/manchester.npz data/processed/synthetic_v3_clean.npz \
  --run-name a3_synth_s<s> \
  --epochs 150 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --ema-momentum 0.997 \
  --vicreg-var-weight 0 \
  --vicreg-cov-weight 0 \
  --num-workers 0 \
  --log-every 50 \
  --device mps \
  --seed <s>
```

### 5.3 Evaluation (`scripts/eval_harness.py`, Probe Seeds `0–9`)

```bash
.venv/bin/python -u scripts/eval_harness.py \
  --checkpoint models/checkpoints/<run>/best.pt \
  --pretrain-shards <same shards used in pretraining> \
  --cohorts cgmacros shanghai_split hall \
  --seed <k> \
  --device mps \
  --out models/eval/synth_augment/<run>_seed<k>.md \
  --json-out models/eval/synth_augment/<run>_seed<k>.json
```

### 5.4 Artifact SHA-256 Hashes

| Artifact | SHA-256 |
|---|---|
| `scripts/generate_synthetic_cohort.py` | `687e5bc038c23e37e197508785f9f11d19b17896b3db69d47faf9696c5aaf2ea` |
| `data/processed/synthetic_v3_clean.npz` | `2e1f93354915e217730136808dc1cb0fee7eb95f7205ad9a4c2fce15d76eeaf0` |
| `models/checkpoints/a3_synth_s42/best.pt` | `e49af432ede41025988e6c0427f4e3b5311e7405db8f1f254a070414c2924ff5` |
| `models/checkpoints/a3_synth_s0/best.pt` | `738b474b7233e2cd03ce784fc38364c1dd1c8515a25205e1d2ca6fa59fa24186` |
| `models/checkpoints/a3_synth_s1/best.pt` | `3e8f6efba0b952400e0f2a6ea33f9657e755f3be41483e995311a66584b1886a` |
| `models/checkpoints/a3_masktoken_s42/best.pt` | `785a2b29ba468927e0f33737673939846203b8a5b613bf06965bfca88f3f81a3` |
| `models/checkpoints/a3_masktoken_s0/best.pt` | `4cf01053dbd3d6ae885d9b2f71455bf3b9278f50edfa3ecb3059a3ef49865e0a` |
| `models/checkpoints/a3_masktoken_s1/best.pt` | `a9c37ad9d87ff4637b998ac2eae4371ceab2a8d451271dc19f3b0d1e8a72e3af` |
| `scripts/eval_harness.py` | `ac3864c172a361689c41b5d761a164c8aa39254f9c99992dba65f00943a99ce6` |
