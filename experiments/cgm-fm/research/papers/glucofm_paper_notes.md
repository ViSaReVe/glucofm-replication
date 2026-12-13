# GlucoFM — Technical Notes (Target to Beat)

Source: arXiv 2605.30865 "GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring"
(Google Research, 14 authors, lead Zechen Li & Keerthana Natarajan). Blog: research.google/blog/glucofm-foundation-model-for-continuous-glucose-monitoring/
Fetched: 2026-09-14. Numbers below are as extracted from the arXiv HTML; treat postprandial MAE figures (from the blog summary only, not found in main results table) as **unverified — needs re-check against final/published version or supplementary material**.

## 1. Architecture
- Dual-stream encoder: **state stream** (slow glycemic trend, hourly-level) + **event stream** (short-term deviation), fused before final representation.
- Context encoder: 3-layer Transformer, 4 attention heads, hidden dim 128, FFN dim 256.
- Predictor: 1-layer Transformer (JEPA-style latent predictor, not raw-value decoder).
- Two temporal-dynamics transition heads (lightweight) predict how state/event streams evolve hour-to-hour.
- Preserves observation mask (handles irregular/missing CGM readings explicitly) and time-of-day encoding.
- **Trainable params: 0.72M. Total incl. EMA target branch: 1.18M.** (Deliberately tiny — a linear-probe-friendly representation model, not a big LLM-style foundation model.)

## 2. Pretraining objective (self-supervised, JEPA-style — no raw reconstruction)
1. **Masked Contextual latent pRediction (MCR)**: mask portions of the daily sequence, predict masked latents from context (like I-JEPA).
2. **Temporal Dynamics (TD)**: predict how state/event latents shift hour-to-hour.
- Loss weights λ_MCR = λ_TD = 1.0. EMA momentum 0.997 for target encoder.
- Masking ratio sampled in [0.5, 0.6].

## 3. Input representation
- 24-hour daily grid, Δt = 5 min → **L = 288 grid positions/day**.
- Patchified into 24 non-overlapping 1-hour patches (12 grid steps each).
- Irregular recordings aligned to this grid; missing positions kept as explicit mask, not imputed.

## 4. Pretraining hyperparameters
- Batch size 128, LR 1e-4 (main), 1e-3 (Gaussian bandwidth param), weight decay 1e-2.
- 120 epochs. Single NVIDIA H100 GPU. (Cheap to pretrain — no wall-clock given, but small model + single GPU means **this is very reproducible on our RTX 4090**.)

## 5. Pretraining corpus — 109,066 hours / 477 participants total
| Source | Subjects | Hours | Sensor | Sampling | Public? |
|---|---|---|---|---|---|
| Wear-CGM Phase 1 (Google/Fitbit, IRB Pro00059582) | 105 | ~4 wk obs. | Dexcom G6 Pro | 5 min | **No — private** |
| Wear-CGM Phase 2 (Google/Fitbit, IRB Pro00069880) | 87 | up to 15 days, meal challenges | Dexcom G6 Pro | 5 min | **No — private** |
| Wear-CGM combined | **192** | **75,330** | Dexcom G6 Pro | 5 min | No |
| ShanghaiT2DM (pretrain split) | 44 | 12,414 | FreeStyle Libre | 15 min | Yes (Figshare) |
| Stanford (pretrain split) | 19 | 8,761 | Dexcom | 5 min | Yes |
| BIG IDEAs Lab | 16 | 3,017 | Dexcom | 5 min | Yes (PhysioNet) |
| Colas et al. | 206 | 9,544 | Medtronic iPro | 5 min | Yes |
| **Public total** | **285** | **33,736** | | | |
| **Grand total** | **477** | **109,066** | | | |

**Key insight: ~69% of GlucoFM's pretraining hours (75,330/109,066) come from a private, non-public Google/Fitbit dataset we cannot access.** To beat it on pretraining scale we must out-source public data volume/diversity, since we can't replicate Wear-CGM. This is the central data-strategy problem for CGM-FM.

## 6. Evaluation protocol
- **Subject-disjoint linear probing**: freeze pretrained encoder, train a linear head per task on 4 held-out cohorts, evaluate on disjoint subjects.
- Also tests: cross-dataset transfer (12 scenarios), few-shot adaptation (as low as 1 example/class), multi-day aggregation (up to 7 days, gains up to +14.0 pp PR-AUC on some tasks).

### Eval cohorts (NOT in pretraining set — held out)
| Cohort | Subjects | Hours | Sensors |
|---|---|---|---|
| CGMacros | 45 | 21,374 | Dexcom + Libre (dual) |
| ShanghaiT2DM (eval split) | 65 | 15,634 | Libre |
| Stanford (eval split) | 37 | 27,571 | Dexcom |
| Hall | 56 | 7,090 | — |

### 7 phenotype tasks
1. Diabetes risk assessment
2. Insulin resistance (HOMA-IR / SSPG-based)
3. Beta-cell dysfunction (disposition index)
4. Glucotype classification
5. Hyperlipidemia (lipid panel thresholds)
6. Hypoglycemia detection
7. Obesity classification (BMI ≥ 30)

## 7. Results to beat (Table 3, linear-probe PR-AUC)

Corrected Oct 21, 2026 against the arXiv v2 text. An earlier version of this table had the task labels shifted against the numbers. Its "ShanghaiT2DM – Diabetes 91.9", for example, is really CGMacros insulin resistance. Its two "first wins" (CGMacros IR and Hall diabetes) do not exist.

Window-level PR-AUC, mean over 10 × 5-fold subject-grouped CV. Best in each row in bold.

| Cohort | Task | GlucoFM | CGMformer | GluFormer-tiny | GluFormer-base | CGM-JEPA | X-CGM-JEPA | MantisV2 |
|---|---|---|---|---|---|---|---|---|
| CGMacros | Diabetes (3-class) | **65.9** | 63.3 | 59.4 | 62.9 | 63.0 | 63.6 | 63.6 |
| CGMacros | Insulin resistance | **91.9** | 89.9 | 86.1 | 87.2 | 86.2 | 86.6 | 91.2 |
| CGMacros | Hyperlipidemia | **36.1** | 31.8 | 28.2 | 31.4 | 28.7 | 29.8 | 30.3 |
| CGMacros | Obesity | 64.9 | **68.1** | 60.2 | 61.4 | 55.5 | 55.3 | 62.8 |
| ShanghaiT2DM | Insulin resistance | 67.0 | 54.8 | 58.1 | 56.5 | **69.1** | 66.9 | 64.1 |
| ShanghaiT2DM | Hyperlipidemia | 33.5 | **40.6** | 33.9 | 31.5 | 37.4 | 35.5 | 33.3 |
| ShanghaiT2DM | Hypoglycemia | 21.1 | 11.9 | 17.9 | 11.5 | 17.8 | 16.9 | **22.0** |
| Stanford (private) | Diabetes | **77.3** | 75.9 | 74.3 | 69.8 | 66.4 | 67.4 | 75.2 |
| Stanford (private) | β-cell dysfunction | **69.0** | 62.2 | 63.3 | 61.1 | 58.7 | 60.0 | 65.7 |
| Stanford (private) | Insulin resistance | **67.6** | 61.8 | 64.5 | 56.1 | 61.5 | 61.9 | 64.6 |
| Hall | Diabetes | **66.2** | 51.1 | 48.9 | 51.9 | 59.9 | 59.3 | 57.7 |
| Hall | Insulin resistance | **60.2** | 48.0 | 50.9 | 51.6 | 56.8 | 56.2 | 59.3 |
| Hall | Hyperlipidemia | 14.4 | 18.0 | 21.6 | 16.4 | 17.3 | 17.5 | **25.0** |
| Hall | Glucotype | **88.3** | 79.6 | 75.4 | 82.7 | 87.6 | 87.7 | 81.5 |
| | **Average (14 cells)** | **58.8** | 54.1 | 53.0 | 52.3 | 54.7 | 54.6 | 56.9 |
| | Average, 11 public cells | 55.4 | 50.6 | 49.1 | 49.5 | 52.7 | 52.3 | 53.7 |

GlucoFM is not best on 5 of 14 cells: CGMacros obesity, all three ShanghaiT2DM cells, and Hall hyperlipidemia. Several cells are near chance for every model, including Hall hyperlipidemia (prevalence about 0.13) and ShanghaiT2DM hypoglycemia (9/65 positive).

These numbers are window-level, not subject-level. Our 12-task harness averages days per subject and uses different label thresholds, so its 0.7352 is not comparable to 58.8. For our scores on this protocol over the 11 public cells, see `research/notes/glucofm_protocol_oct21.md`: v3 54.1 and 6-stat control 53.7, against GlucoFM's 55.4.

## 8. Stated limitations / Google's own roadmap (= our opportunity map)
- Independently-processed 24h windows only — **no native multi-day/long-horizon modeling**.
- No real-time/streaming inference story.
- Trained on relatively narrow populations; authors want "larger and more diverse populations."
- **No glucose forecasting (point prediction) capability** — it's a representation/classification model only, not a forecaster. (Blog's postprandial-MAE claim is unverified; if true it may be a secondary/appendix result, not central.)
- No code/checkpoints released at preprint time (only "intend to release").

## 9. Competitive angles for CGM-FM
1. **Multi-day / long-horizon native modeling** (explicitly Google's stated gap).
2. **Actual forecasting head** (point + probabilistic glucose trajectory forecasting), not just classification probing — broader product surface.
3. **Larger public-data pretraining corpus** via aggregation (see dataset_catalog.md) to offset losing access to the private 75,330h Wear-CGM set.
4. **Open weights/code + benchmark reproducibility** as a market-positioning wedge if Google delays release.
5. **Real-time/streaming inference** for on-device or app deployment (product angle, not just research).
