# GlucoFM — Research Notes

Source paper: **GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring**
arXiv: [2605.30865](https://arxiv.org/abs/2605.30865) ([HTML](https://arxiv.org/html/2605.30865v1), [PDF](https://arxiv.org/pdf/2605.30865))
Google Research blog: https://research.google/blog/glucofm-foundation-model-for-continuous-glucose-monitoring/
Submitted: May 29, 2026 (v1); revised Aug 25, 2026 (v2). Category: cs.LG.

**Authors:** Zechen Li, Keerthana Natarajan, Weizhi Zhang, Menglian Zhou, Simon A. Lee, Yuwei Zhang, Maxwell A. Xu, Zeinab Esmaeilpour, Flora D. Salim, Mark Malhotra, Lindsey Sunden, Shwetak Patel, Yuzhe Yang, Ahmed A. Metwally. (Google Research, with academic collaborators — affiliations not fully broken out in the fetched text; Shwetak Patel and Yuzhe Yang are known to hold joint Google/academic appointments.)

Status: research prototype; "has not been cleared or approved by any regulatory authority, not intended to diagnose, treat, cure or prevent disease."

## Abstract (verbatim, key excerpt)
"Continuous glucose monitoring (CGM) provides a dense view of daily metabolic physiology, yet existing generic time-series and CGM-specific foundation models often encode glucose traces as entangled single-stream sequences, leaving their multiscale temporal structure only implicitly modeled. We present GlucoFM, a lightweight CGM foundation model that aligns irregular recordings to a 24-hour chronological grid, preserves observation masks, and decomposes glucose dynamics into slow-varying glycemic trend and short-term deviation streams."

## Architecture

- **Dual-stream state/event design**: decomposes each CGM trace into a slow-varying **state (glycemic trend)** stream and a fast-varying **event (short-term deviation)** stream, using a learnable **causal Gaussian filter** with bandwidth σ constrained to 2.0–12.0 grid steps (~10–60 min) to separate the two.
- **Grid alignment**: irregular recordings aligned to a fixed **24-hour chronological grid at 5-minute resolution (288 positions/day)**; observation masks preserved (distinguishes real vs. missing/interpolated samples) rather than dense interpolation.
- **Patch tokenization**: 24 non-overlapping **hourly patches**; state and event tokens fused into unified **128-dimensional** physiological patch tokens plus **circular time-of-day embeddings**.
- **Model size**: encoder = **0.72M trainable params**, **1.18M total params** during pretraining (includes EMA target + predictor). Backbone: context encoder, 4 attention heads, 256-dim feed-forward, plus a lightweight 1-layer predictor head, hidden dim 128. **Correction (2026-09-14): this file originally said "33-layer" — that's a mis-extraction. A direct fetch of the arXiv HTML source (see `glucofm_paper_notes.md` §1, quoted verbatim from the paper) confirms it is a 3-layer context encoder, which also matches the 0.72M param count — an implementation check in `src/cgmfm/model.py` gives 625K trainable params at 3 layers, within 13% of the paper's figure. Treat `glucofm_paper_notes.md` as authoritative on architecture depth; this file's baseline-comparison tables (below) remain useful and are unaffected.
- **Pretraining objectives (JEPA-style, latent-space prediction, not raw-value reconstruction)**:
  1. **Masked Contextual Representation (MCR)**: mask 50–60% of temporal patches; context encoder + EMA target encoder predict latent representations of masked patches from fused daily context.
  2. **Temporal Dynamics (TD) modeling**: predict next-patch state and event latent representations via lightweight transition heads (residual update form).
  - Combined loss: λ_MCR = λ_TD = 1.0 (equal weighting); ablations show optimal λ_TD range 0.6–1.0.
- **CGM-aware augmentations** used in pretraining: value perturbations, and (more impactful per ablations) **structural sparsification** simulating heterogeneous sampling intervals/device dropout — i.e., synthetic baseline drift, sparse sampling, sensor disconnection.

## Pretraining corpus — 109,066 hours / 477 subjects total

| Source | Subjects | Hours | Sampling |
|---|---|---|---|
| Wear-CGM | 192 | 75,330 | mixed |
| ShanghaiT2DM | 44 | 12,414 | 15-min (Libre) |
| Stanford (Snyder-lab cohort) | 19 | 8,761 | 5-min (Dexcom) |
| BIG IDEAs Lab | 16 | 3,017 | 5-min |
| Colas et al. (healthy/non-diabetic) | 206 | 9,544 | mixed |
| **Total** | **477** | **109,066** | 5-min & 15-min mixed |

**"Wear-CGM" identified**: this is a private, internal Google/Fitbit dataset — NOT publicly available. It appears to be composed of two IRB-approved internal studies ("Wear-CGM Phase 1", IRB Pro00059582, 105 subjects, ~4-week observation; "Wear-CGM Phase 2", IRB Pro00069880, 87 subjects, up to 15 days with meal challenges), both using Dexcom G6 Pro at 5-min sampling, combining to the 192 subjects / 75,330 hours reported. **This single private dataset accounts for ~69% of GlucoFM's total pretraining hours** — meaning CGM-FM cannot replicate GlucoFM's exact corpus and must instead out-source it in public-data volume/diversity. Of GlucoFM's 477 pretraining subjects, only 285 (33,736 hours: ShanghaiT2DM, Stanford, BIG IDEAs, Colas) are drawn from datasets with any public availability. See `research/datasets/dataset_catalog.md` for the CGM-FM sourcing plan.

**Additional confirmed pretraining hyperparameters**: batch size 128; LR 1e-4 (main), 1e-3 (Gaussian bandwidth parameter σ); weight decay 1e-2; 120 epochs; trained on a single NVIDIA H100 GPU (i.e., cheap/reproducible — no large cluster required, which is good news for CGM-FM's own training budget).

**Full per-task linear-probe PR-AUC table** (subject-disjoint; higher is better):

The table that was here had its task labels shifted against the numbers (corrected Oct 21, 2026). The full 14-cell table, with the cohort and task for each value, is in `glucofm_paper_notes.md` section 7.

GlucoFM PR-AUC by cell:
- CGMacros: diabetes 65.9, insulin resistance 91.9, hyperlipidemia 36.1, obesity 64.9.
- ShanghaiT2DM: insulin resistance 67.0, hyperlipidemia 33.5, hypoglycemia 21.1.
- Stanford: diabetes 77.3, β-cell dysfunction 69.0, insulin resistance 67.6.
- Hall: diabetes 66.2, insulin resistance 60.2, hyperlipidemia 14.4, glucotype 88.3.
- Average 58.8.

GlucoFM is not best on CGMacros obesity (CGMformer 68.1), ShanghaiT2DM insulin resistance (CGM-JEPA 69.1), ShanghaiT2DM hyperlipidemia (CGMformer 40.6), ShanghaiT2DM hypoglycemia (MantisV2 22.0) or Hall hyperlipidemia (MantisV2 25.0).

Multi-day aggregation (up to 7-day pooling of frozen daily embeddings) produces gains of up to **+14.0 pp PR-AUC** on some tasks over single-day windows.

Stated limitations / Google's own roadmap (= CGM-FM's opportunity map): GlucoFM only models independently-processed 24h windows (no native multi-day/long-horizon modeling); no real-time/streaming inference story; trained on relatively narrow populations (authors explicitly want "larger and more diverse populations" — directly what CGM-FM's data-sourcing plan targets); it is a representation/classification model only — no native glucose forecasting/point-prediction capability; no code or checkpoints released at preprint time (only an intent to release stated).

## Evaluation protocol

- **Subject-disjoint linear probing** (frozen encoder, linear probe head) across **4 cohorts, 203 participants total, 71,669 hours**:
  1. **CGMacros** — 45 subjects, ~10 days each, dual Dexcom + Libre sensors.
  2. **ShanghaiT2DM** — 65 subjects, Libre at 15-min.
  3. **Stanford** — 37 subjects, Dexcom at 5-min.
  4. **Hall** — 56 subjects, Dexcom at 5-min. (Likely the Hall et al. 2018 PLOS Biology non-diabetic CGM cohort from the Snyder lab — same lineage as "Stanford" line above; needs confirmation.)

- **Seven phenotype-classification tasks** (PR-AUC primary metric; also report ROC-AUC, Macro-F1):
  1. Diabetes risk (3-class: normoglycemic / prediabetic / type-2)
  2. Insulin resistance (binary, HOMA-IR threshold 2.9)
  3. β-cell dysfunction (binary, disposition-index median split)
  4. Hyperlipidemia (binary, lipid-panel thresholds)
  5. Hypoglycemia (binary)
  6. Obesity (binary, BMI ≥ 30)
  7. Glucotype classification

- **Additional evals**: postprandial glycemic-response MAE forecasting; cross-dataset transfer (train on one cohort, test on another — 24 cohort-pairs evaluated); few-shot adaptation (1–2 labeled subjects/class); multiday subject-level aggregation (K-day pooling of frozen daily embeddings, best with concat(mean,max), gains grow to 7 days); GMI (glucose management indicator) rule-based baseline comparison (Macro-F1).

## Baselines & reported results

**Task-averaged PR-AUC across 14 cohort-task evaluations:**

| Model | Params | Pretraining data | Avg PR-AUC |
|---|---|---|---|
| **GlucoFM** | 0.72M | 109,066 hrs / 477 subj | **58.8** |
| CGM-JEPA (retrained on same corpus) | 0.52M | same as GlucoFM | 54.7 |
| X-CGM-JEPA (retrained) | — | same as GlucoFM | 54.6 |
| CGMformer (external, pretrained separately) | — | 964-subject corpus | 54.1 |
| MantisV2 (general time-series) | 4.2M | — | 56.9 |
| GluFormer-tiny (retrained) | 0.65M | same as GlucoFM | 53.0 |
| GluFormer-base (retrained) | 135M | same as GlucoFM | 52.3 |
| MOMENT (general time-series) | 385M | — | 50.8 |
| Chronos-2 (general time-series) | 120M | — | 50.4 |

Other headline numbers:
- ROC-AUC task average: GlucoFM 66.7 (best).
- Macro-F1 task average: GlucoFM 59.9 (best).
- GlucoFM ranks 1st/2nd on 11 of 14 task-dataset evaluations; 1st on 21 of 24 cross-dataset-transfer evaluations.
- Reported overall gain: "+5.8 pp PR-AUC on average vs. best-performing GluFormer variant" (blog); "+4.1 pp vs. prior CGM-specific models" and "58.8 vs. 54.7 for strongest CGM-specific baseline" (paper body — slightly different framing/denominator between blog and paper, note discrepancy).
- Task highlights: leads PR-AUC on **all** diabetes-risk and β-cell-dysfunction tasks, and 3 of 4 insulin-resistance tasks.
- Example per-cohort PR-AUC: CGMacros diabetes 65.9, CGMacros insulin resistance 91.9, Stanford diabetes 77.3, Hall insulin resistance 60.2.
- Cross-dataset transfer: Stanford→Hall diabetes 61.6 PR-AUC (+3.0 over 2nd best); Hall→Stanford diabetes 73.4 (+5.2); CGMacros→Hall insulin resistance 61.7 (+8.1).
- GMI-rule comparison (Macro-F1): Stanford 67.0 vs GMI 59.6; CGMacros-Dexcom 53.7 vs GMI 36.3; CGMacros-Fused 65.9 vs GMI 56.9.
- Data-efficiency: with only 20% of the pretraining corpus, GlucoFM already matches the best CGM-specific baseline trained on 100% of its own corpus; performance still rising at 100%, not yet saturated.
- Ablations: dual-stream > raw-input-only, state-only, or event-only (event-only weakest); mask-aware handling of missingness beats dense interpolation even with added sparsification augmentation.

## Baseline model details

### CGMformer
- Attention-based transformer, self-supervised pretrained on a "well-controlled and diverse" CGM corpus (~964 subjects per GlucoFM's citation) to learn representations of an individual's intrinsic metabolic state.
- **Tokenization**: glucose values discretized into bins/levels and ordered by timestamp like a sentence, so standard transformer/attention machinery applies.
- **Pretraining task**: masked language-model-style objective — 45–60% of tokens masked, model predicts glucose level at masked positions.
- **Downstream uses**: diabetes screening, glucotype/subtyping, postprandial glucose prediction, dietary suggestion.
- Published in *Nature* (per search: "A foundation model for continuous glucose monitoring data," Nature 2026, vol 650 issue 8103) — note: search results conflated CGMformer/GluFormer Nature citations; the Nature paper (vol 650, pp 978–986; authors Lutsker, Sapir, Shilo, Merino, Godneva, et al., Segal lab) appears to correspond to **GluFormer**, not CGMformer — needs verification by reading the actual CGMformer paper if precise citation is needed for CGM-FM's writeup.
- Related arXiv: [2408.11876](https://arxiv.org/abs/2408.11876) "From Glucose Patterns to Health Outcomes: A Generalizable Foundation Model for Continuous Glucose Monitor Data Analysis" — likely the CGMformer preprint lineage; confirm before citing.

### GluFormer
- Generative, **autoregressive** transformer foundation model (GPT/Gemini-style architecture) for CGM, from the Weizmann Institute (Eran Segal lab), in collaboration with NVIDIA's Israel research center / MBZUAI coverage.
- **Pretraining data**: >10 million glucose measurements from **10,812 adults**, mostly non-diabetic.
- **Generalization**: representations transferred across **19 external cohorts** spanning **5 countries, 8 CGM device types**, and diverse states (prediabetes, T1D, T2D, gestational diabetes, obesity).
- **Published**: Nature, 2026, vol. 650, issue 8103, pp. 978–986. Authors include Lutsker, Sapir, Shilo, Merino, Godneva, et al.; Segal senior author.
- **Headline results**: outperforms current clinical CGM-analysis standard at forecasting visceral adipose tissue (VAT) and fasting glucose up to 4 years ahead; applied retrospectively to CGM data from 12 years earlier in a 580-adult cohort, correctly flagged 66% of those who later developed diabetes and 69% of cardiovascular-related deaths.
- GlucoFM retrains two size variants on GlucoFM's own pretraining corpus for fair comparison: **GluFormer-tiny (0.65M params)** and **GluFormer-base (135M params)**.
- GitHub (official implementation): https://github.com/Guylu/GluFormer

### CGM-JEPA / X-CGM-JEPA
- Self-supervised **Joint Embedding Predictive Architecture (JEPA)** for CGM time series — predicts **latent representations of masked patches** rather than reconstructing raw glucose values, encouraging encoders to capture higher-level structure robust to view changes.
- arXiv: [2605.00933](https://arxiv.org/abs/2605.00933) ("CGM-JEPA: Learning Consistent Continuous Glucose Monitor Representations via Predictive Self-Supervised Pretraining"); GitHub: https://github.com/cruiseresearchgroup/CGM-JEPA (CRUISE research group — likely UNSW/Flora Salim's group, who is also a GlucoFM co-author, suggesting close lineage between CGM-JEPA and GlucoFM).
- **Objective**: masked representation prediction over 1-day CGM windows — predicts latent reps of masked temporal patches from visible context (same JEPA family as GlucoFM's MCR objective, but single-stream).
- **X-CGM-JEPA variant**: adds a second "Glucodensity" (distributional) view — KDE-based 2D joint density grids over glucose-speed, glucose-acceleration, and speed-acceleration pairs (speed/accel = 1st/2nd-order glucose differences) — to improve robustness under distribution shift.
- **Evaluated on**: metabolic subphenotype classification (insulin resistance, β-cell dysfunction) via AUROC. X-CGM-JEPA ranks 1st/2nd on AUROC for both endpoints across all three regimes tested, beating strongest baseline by up to +6.5 pp in cohort generalization and +3.6 pp in venous-to-CGM transfer.
- GlucoFM retrains CGM-JEPA (0.52M params) and X-CGM-JEPA on its own corpus as its closest architectural baseline — and beats both (58.8 vs 54.7/54.6 avg PR-AUC).

## Implications for CGM-FM

1. **Scale bar to clear**: 109,066 hours / 477 subjects for pretraining. CGM-FM should target several multiples of this — realistically 300K–1M+ hours and 2,000–10,000+ subjects is achievable once large gated cohorts (T1DEXI: ~520 subjects/~10M CGM-days-equivalent scale, Tidepool Big Data Donation: >26,000 users historically, AI-READI: type-2-diabetes-focused multi-modal cohort) are added to the freely-open corpus. See `research/datasets/dataset_catalog.md`.
2. **Eval parity**: to claim "beats GlucoFM" credibly, CGM-FM needs the *same* or a superset of the 4 eval cohorts (CGMacros, ShanghaiT2DM, Stanford/Snyder-lab, Hall) and the same 7-task battery with subject-disjoint linear probing, PR-AUC primary. CGMacros and ShanghaiT2DM are both freely downloadable (see catalog) — high priority to acquire for direct comparability. The "Stanford" and "Hall" cohorts trace to the Snyder-lab / Stanford Human Metabolic Health line of studies (iglu ecosystem) and may require separate identification/access.
3. **Baselines to reproduce/beat**: CGMformer, GluFormer (tiny + base), CGM-JEPA, X-CGM-JEPA, plus general TS foundation models (Chronos-2, MOMENT, MantisV2) that GlucoFM already beat — useful as an easy secondary bar.
4. **Architecture lesson**: GlucoFM's edge comes from decomposing state/event streams + mask-aware handling of missingness + latent (not raw-value) prediction targets — all reusable ideas for CGM-FM's own architecture design, independent of data scale.

## Gaps / follow-ups needed
- Exact composition/provenance of "Wear-CGM" (192 subj / 75,330 hrs) — largest single component of GlucoFM's pretraining corpus but not identified by name in fetched text; may require reading full PDF/appendix.
- Precise identity of the "Stanford" and "Hall" eval cohorts (likely Snyder-lab CGM studies feeding the `iglu` R package ecosystem) — needs direct confirmation, as this affects whether CGM-FM can obtain matching eval data.
- Full author-affiliation list and venue (conference/journal target) not resolved from abstract fetch alone — re-check PDF if needed.
- CGMformer's exact citation/venue is ambiguous in search results (may be conflated with GluFormer's Nature paper) — verify original CGMformer source before citing in CGM-FM's own paper.
