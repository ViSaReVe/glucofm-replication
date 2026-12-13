# CGM-FM

**A foundation model for continuous glucose monitoring.**
Self-supervised, compact (0.63M parameters), and built to learn clinically useful
representations of glucose dynamics from CGM traces alone.

---

## Status

Not a matched win over GlucoFM.

Standing checkpoint: A3 (`a3_masktoken`, `a3_masktoken_rep1`). 12-task average PR-AUC **0.677** and **0.681** (two-run mean **0.679**; a seed-42 diagnostic run scored 0.659, a 0.022 range across three runs, see the scoreboard's Seed variance note), control **0.635**, beats the control on **9 and 10 of 12** tasks. The earlier `baseline_v9_hallheldout` (0.646) was scored on the old harness and is not comparable. Full table: [`research/scoreboard.md`](research/scoreboard.md). Narrative log: [`research/notes/research_log_oct23_onwards.md`](research/notes/research_log_oct23_onwards.md).

---

## Approach

CGM-FM reproduces and extends the dual-stream JEPA recipe of Google's
[GlucoFM](research/papers/glucofm_paper_notes.md) (arXiv 2605.30865):

- **Dual-stream encoder.** A slow *state* stream (mask-aware moving average, 24 grid steps / 2 hours) and a fast *event* stream (residual, zeroed where unobserved) are each cut into 24 hourly patches of 12 steps. Each patch is projected to 128-d. A learned hour embedding (`nn.Embedding` over the 24 hours, shared by both streams) and a stream-type embedding are added, and the two streams are concatenated into a 48-token sequence. A fully missing patch is replaced by a learned mask token. Hour-of-day is not a circular (sine/cosine) encoding, and state and event are not fused into one token per hour (`src/cgmfm/model.py`, `DualStreamEncoder`).
- **Latent prediction, not reconstruction.** Masked contextual latent prediction plus temporal-dynamics heads, trained against an EMA target encoder. The loss also adds VICReg on the mean-pooled online embedding. Defaults in `GlucoFMStyleJEPA` and `scripts/pretrain_baseline.py` are variance weight 25 and covariance weight 1. Disabling VICReg means passing both weights as 0.
- **Evaluated by linear probing** on subject-disjoint, held-out cohorts, always against a
  no-learning control so that gains reflect the representation rather than glucose statistics.

---

## Benchmark

Published comparisons and the standing CGM-FM run are in [`research/scoreboard.md`](research/scoreboard.md). GlucoFM's 58.8 is PR-AUC ×100 on that paper's own 7-task / 4-cohort protocol. A higher number on our harness is not that comparison.

What is still required for a matched claim, also tracked on the scoreboard:

1. Match GlucoFM's label construction for each task (not recoverable from the paper text we have).
2. Evaluate on all four of its cohorts. The Stanford split is unidentified.
3. Beat the hand-crafted control consistently on the scoreboard's task list.
4. Raise eval N. Fold-level PR-AUC standard deviations on these cohorts are large.

---

## Repository

| Path | Contents |
|---|---|
| `src/cgmfm/` | `data.py` (grid resampling, day-grid dataset), `model.py` (dual-stream JEPA), `system.py` (forecaster + phenotyping), `cohorts.py`, `labels.py`, `splits.py` |
| `scripts/` | corpus build, pretraining, evaluation harness, synthetic cohort generator |
| `research/scoreboard.md` | Iteration-by-iteration results vs. the state of the art |
| `research/papers/` | Notes on GlucoFM, GluFormer, CGM-LSM, CGMformer, CGM-JEPA |
| `research/datasets/` | Catalog of public and gated CGM datasets with access instructions |
| `research/notes/` | Per-experiment write-ups, diagnostics, and the research log |
| `research/figures/` | Result JSONs and figure scripts |
| `models/pca/` | Small pretrain-only PCA projections used by the `v3` readout |

Raw data (`data/raw/`), processed shards (`data/processed/`) and checkpoints
(`models/checkpoints/`) are gitignored. Source datasets keep their own licenses and are not
redistributed here.

---

## Quickstart

Run every command below from `experiments/cgm-fm/`. Requires Python 3.10+, PyTorch 2.5.1 (CUDA 12.4 for GPU runs), and
`pandas scikit-learn einops scipy matplotlib tqdm pyarrow`.

```bash
# smoke test on synthetic data (no GPU, no real data needed)
python scripts/pretrain_baseline.py --synthetic --epochs 2 --batch-size 32

# Pretrain on the non-eval shards only. cgmacros, shanghai, and hall_2018 stay held out.
# VICReg is on by default (var 25, cov 1). Pass both weights as 0 to disable it.
python scripts/pretrain_baseline.py \
  --shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz \
           data/processed/azt1d.npz data/processed/manchester.npz \
  --run-name baseline_v0
```

---

## References

- **GlucoFM**, Google Research. arXiv 2605.30865
- **GluFormer**, Lutsker et al., *Nature* 2025 · arXiv 2408.11876
- **CGM-LSM**, Luo et al. · arXiv 2412.09727
