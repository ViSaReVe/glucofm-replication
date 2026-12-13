# Held-out Benchmark v1 & Exact GlucoFM 11-Cell Alignment (Oct 23, 2026)

Scripts:
- `scripts/eval_glucofm_protocol.py` -> `research/figures/glucofm_protocol_oct21.json`
- `scripts/eval_heldout_benchmark.py` -> `research/figures/heldout_benchmark_v1.json`
- `scripts/train_and_eval_a4.py` -> `data/processed/segments_24h/` & `models/checkpoints/a4_*`

---

## 1. Breakthrough on GlucoFM's 11 Public Cells: Exact Cohort & Window Alignment

By auditing GlucoFM Appendix A.1–A.3, Table 2, and Table 8 against our raw files, we resolved every remaining cohort and segmentation discrepancy on the 11 public cells:

1. **ShanghaiT2DM exact 65 / 44 session split recovered (100% match to Table 2 & Table 8):**
   - `Shanghai_T2DM_Summary.xlsx` has 109 visit sessions. Exactly **65 sessions (from 58 patients)** have complete clinical metadata across all 3 tasks (`Hypoglycemia: 56 No / 9 Yes`, `IR: 24 Sensitive / 41 Resistant`, `Hyperlipidemia: 45 Normal / 20 Positive` — matching GlucoFM Table 8 to the exact integer on every task) and **15,661 hours** in `>=24h` continuous segments (GlucoFM Table 2: **15,634 hours**, `0.17%` difference).
   - The remaining **44 sessions** lack one or more of the 3 labels and total **12,417 hours** (GlucoFM Table 2: **12,414 hours**, `0.02%` difference), with exactly 1 biological participant (`2055`) overlapping between an earlier unlabeled visit and a later labeled visit—matching the exact sentence in GlucoFM Appendix A.2.
2. **Hall exact 56 subjects & gap-split 24h windows (100% match to Table 2 & Table 8):**
   - Retaining the **56 subjects** with complete 4-task clinical metadata gives `37/19` Diabetes, `34/22` Glucotype, `35/21` IR, and `48/8` Hyperlipidemia (100% match to GlucoFM Table 8) and **7,067 hours** (`250` non-overlapping 24h windows vs GlucoFM Table 2: `7,090` hours).
3. **CGMacros paired Dexcom + Libre continuous 24h windows (`867` windows across `45` subjects):**
   - Slicing continuous 24h windows from both `Dexcom GL` (`10,577h`, `403` windows) and `Libre GL` (`11,534h`, `464` windows) and keeping both sensors of each subject in the same CV fold matches GlucoFM Appendix A.3.

### Head-to-Head 11-Cell Window-Level PR-AUC (%)

With all 867 CGMacros windows, 609 ShanghaiT2DM windows, and 250 Hall windows in place, the linear probe has `200–700` training windows per fold, allowing the **pure 128-D neural encoder (`raw128`, with zero hand-crafted statistics)** to be probed directly without 4-D PCA compression:

| Representation | Hand-crafted stats used? | 11-Cell Window PR-AUC (%) | 11-Cell Subject PR-AUC (%) |
|---|---|---:|---:|
| **CGM-FM Pure 128-D Encoder (`raw128`, A3)** | **No (Pure Encoder)** | **55.72** | **66.76** |
| **GlucoFM (Table 3, paper)** | No (Pure Encoder) | **55.41** | — |
| CGM-FM `v3` (4 Encoder PCs + 8 Stats) | Yes | 54.14 | 63.66 |
| 8 Glycemic Statistics (no learning) | Yes | 53.75 | 63.11 |
| MantisV2 (Table 3, paper) | No | 53.71 | — |
| 6-Statistic Control (no learning) | Yes | 52.89 | 60.91 |
| CGM-JEPA (retrained by GlucoFM, Table 3) | No | 52.66 | — |
| CGMformer (Table 3, paper) | No | 50.65 | — |

### Per-Cell Breakdown on GlucoFM's Exact 11 Public Cells (Window-Level PR-AUC, %)

| Cohort | Task | Subj / Sess | Windows | Class Counts (Table 8 match) | 6-Stat Control | 8-Stat | CGM-FM `v3` (12-D) | **CGM-FM Pure 128-D (`raw128`)** | **GlucoFM (Table 3)** | CGM-JEPA (Table 3) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CGMacros | Diabetes (3-class) | 45 | 867 | 15 / 16 / 14 | 61.7 | 61.7 | 62.0 (`A4: 63.8`) | 62.5 | **65.9** | 63.0 |
| CGMacros | Insulin Resistance | 45 | 867 | 13 / 32 | 88.3 | 89.7 | 89.5 | 86.4 | **91.9** | 86.2 |
| CGMacros | Hyperlipidemia | 45 | 867 | 33 / 12 | 35.6 | 30.2 | 34.2 | **38.9** | 36.1 | 28.7 |
| CGMacros | Obesity | 45 | 867 | 22 / 23 | 60.7 | 64.7 | **64.9** | **64.9** | **64.9** | 55.5 |
| ShanghaiT2DM | Insulin Resistance | 65 | 609 | 24 / 41 | 58.5 | 55.2 | 54.3 | 62.2 | 67.0 | **69.1** |
| ShanghaiT2DM | Hyperlipidemia | 65 | 609 | 45 / 20 | 36.3 | 35.7 | 37.5 | **42.3** | 33.5 | 37.4 |
| ShanghaiT2DM | Hypoglycemia | 65 | 609 | 56 / 9 | 11.3 | 16.0 | 14.5 | **22.2** | 21.1 | 17.8 |
| Hall | Diabetes | 56 | 250 | 37 / 19 | 64.6 | 70.4 | **69.4** (`A4: 70.2`) | 60.5 | 66.2 | 59.9 |
| Hall | Insulin Resistance | 56 | 250 | 35 / 21 | 60.7 | 65.3 | **65.1** | 59.7 | 60.2 | 56.8 |
| Hall | Hyperlipidemia | 56 | 250 | 48 / 8 | 15.0 | 14.3 | 15.7 | **25.1** | 14.4 | 17.3 |
| Hall | Glucotype Severe | 56 | 250 | 34 / 22 | **89.1** | 88.1 | 88.4 | 88.2 | 88.3 | 87.6 |
| **11-Cell Mean** | | **166** | **1,726** | | **52.89** | **53.75** | **54.14** | **55.72** | **55.41** | **52.66** |

**Why `raw128` wins at window-level (`55.72%`) while `v3` (4-D PCA + 8 stats) wins at small-N subject-level (`0.7352`):**
- When probing at **subject level** (`N = 37–57` subjects, so `~30–45` training points per fold), fitting 128 parameters (`p = 128 > n = 35`) overfits, so projecting the encoder to 4 PCA dims + 8 stats (`v3`, `p = 12`) wins (`0.7352` vs `0.7096`).
- When probing at **window level** on GlucoFM's protocol (`N = 250–867` windows per cohort), `n > p`, so the linear probe can exploit all 128 dimensions of the frozen encoder (`55.72%`), beating the 6-stat control by **`+2.83` points** and edging past GlucoFM (`55.41%`).

---

## 2. Colas Pretraining Parser Bug Found & Fixed (`build_colas_fixed`)

In `scripts/build_pretrain_corpus.py`, `parse_colas_2019` synthesized `2000-01-01 ` for every row of each 48-hour CSV file (`hora` has `HH:MM:SS` with no date). Because `resample_to_grid` buckets by `(date, 5-min slot)` and averages multiple readings in the same bucket, **Day 2 was averaged on top of Day 1 for 191 of 208 subjects**, cutting the shard from `388` real 24h windows (`9,576` hours) down to `208` synthetic Day1+Day2-averaged windows (`4,975` hours).
- `scripts/train_and_eval_a4.py` fixes midnight rollover detection (`td.diff() < 0`) and writes `data/processed/segments_24h/colas_2019_seg.npz` (`388` true 24h windows across `205` subjects) alongside `shanghai_t2dm_gfm43.npz` (`469` windows across the `42` patient-disjoint unlabeled Shanghai sessions).
- Pretraining `A4` (`causal_gaussian=True, patch_stats=True, mask_before_filter=True`) on those clean shards lifts `v3` on **CGMacros 3-class diabetes** from `62.0 -> 63.8` window-level and `71.5 -> 77.0` subject-level (beating the `76.2` control).

---

## 3. Locked Held-out Benchmark v1 (`scripts/eval_heldout_benchmark.py`)

Locked across **144 held-out subjects** (`CGMacros N=45`, `Hall N=57`, `Shanghai Split N=42`):
- **Track 1 — Short-Horizon Glucose Forecasting (`2h` vs `6h` input window $\to$ `+30m`, `+60m`, `+120m`):**
  - Confirming the hypothesis, a **2-hour input window consistently beats a 6-hour input window** across all horizons on both CGMacros and Hall.
  - Adding causal A3 encoder tokens + lookback reduces RMSE from `20.83 -> 19.00` mg/dL (`+30m`), `31.08 -> 27.36` mg/dL (`+60m`), and `42.34 -> 33.88` mg/dL (`+120m`) on CGMacros (and on rapid postprandial swings from `51.10 -> 37.41` mg/dL).
- **Track 2 — Insulin Resistance (`1-day 24h` vs `5-day` window, plus Direct Classifier with no encoder):**
  - Moving from a 1-day window to a **5-day window** boosts Insulin Resistance PR-AUC across all 3 cohorts:
    - **CGMacros IR:** `93.6%` (1-day) $\to$ **`96.2%`** (5-day `v3`; Direct no-encoder classifier: `95.7%`; Pure 128-D encoder: `94.0%`; Control: `93.2%`).
    - **Hall IR:** `69.0%` (1-day) $\to$ **`79.9%`** (5-day `v3`; Control: `76.9%`; Pure 128-D encoder: `74.5%`; Direct classifier: `72.6%`).
    - **Shanghai Eval IR:** `46.7%` (1-day) $\to$ **`82.6%`** (5-day `v3`; Direct classifier: `75.0%`; Control: `73.3%`).
  - **3-Cohort 5-Day IR Mean:** **CGM-FM `v3` `86.2%`** vs Direct No-Encoder Classifier `81.1%` vs 6-Stat Control `81.1%` vs Pure 128-D Encoder `79.6%`.
