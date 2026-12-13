#!/usr/bin/env python
"""
Embedding rank diagnostics: what is the dominant direction, and how much of the
probe score lives in the top few principal components?

For each frozen checkpoint, take the harness's 128-D subject embeddings
(eval_harness.embed_subjects) for every subject of the eval cohorts and fit one
PCA on all of them together (unsupervised, no labels; it sees the subjects that
later land in test folds).
  (a) PC identity: R^2 (squared Pearson correlation) of PC1, PC2 and PC3 scores
      with per-subject mean glucose (the control's first statistic,
      eval_harness.handcrafted_features: mean over all of a subject's
      readings), pooled and within each cohort, plus each PC's share of
      variance.
  (b) Top-k probe: the scores on the first k PCs, k in {1, 2, 5, 10, 32, 128},
      probed on the 12 tasks with the harness probe (eval_harness.probe_task:
      StandardScaler + L2 logistic, C=1, class_weight balanced,
      StratifiedKFold(5)) over probe seeds 0-9. The raw 128-D embedding (the
      harness baseline) and the 6-stat control are probed the same way as
      references. k=128 is the full rotation; after the probe's per-feature
      standardization it is the whitened embedding, not the raw baseline.

Read-only with respect to the harness: it imports the harness's embedder,
control features, labels, alignment, leakage guard and probe, and changes none
of them.

Usage:
  python scripts/diag_rank.py \\
    --checkpoints models/checkpoints/a3_masktoken/best.pt \\
                  models/checkpoints/a3_masktoken_rep1/best.pt \\
                  models/checkpoints/a3_masktoken_s42/best.pt \\
    --pretrain-shards data/processed/big_ideas_lab.npz data/processed/colas_2019.npz \\
                      data/processed/azt1d.npz data/processed/manchester.npz \\
    --device mps
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness as eh  # noqa: E402

K_GRID = [1, 2, 5, 10, 32, 128]
N_PC_ID = 3
ARMS = [f"k={k}" for k in K_GRID] + ["raw 128-D", "control"]


def load_model(path: str, device):
    model = eh.GlucoFMStyleJEPA().to(device)
    ckpt = torch.load(eh.ROOT / path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, int(ckpt["epoch"])


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def fmt(scores) -> str:
    return f"{np.mean(scores):.3f} ± {np.std(scores):.3f}"


def r2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--pretrain-shards", nargs="+", required=True,
                    help="shards the checkpoints were pretrained on; same leakage guard as the harness")
    ap.add_argument("--cohorts", nargs="+", default=["cgmacros", "shanghai", "hall"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    ap.add_argument("--out", default="research/notes/rank_diag.md")
    args = ap.parse_args()

    eh.check_no_pretrain_overlap(args.pretrain_shards, args.cohorts)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    shards = {c: eh.ROOT / eh.COHORTS[c]["shard"] for c in args.cohorts}
    hc = {c: eh.handcrafted_features(shards[c]) for c in args.cohorts}
    labels = {c: eh.COHORTS[c]["labels"]() for c in args.cohorts}

    sections, summary = [], {}
    for ckpt_path in args.checkpoints:
        model, epoch = load_model(ckpt_path, device)
        print(f"\n=== {ckpt_path} (epoch {epoch}) ===")

        # subject embeddings (harness) aligned with the control stats, all cohorts
        frames = {}
        for c in args.cohorts:
            emb = eh.embed_subjects(model, shards[c], device)
            frames[c] = eh.align_cohort_frames(emb, hc[c], labels[c], c)
        X_all = np.vstack([np.stack(frames[c]["model_embedding"].values) for c in args.cohorts])
        glucose_all = np.concatenate([np.stack(frames[c]["hc_embedding"].values)[:, 0] for c in args.cohorts])
        groups = np.concatenate([[c] * len(frames[c]) for c in args.cohorts])
        if X_all.shape[0] <= max(K_GRID):
            raise SystemExit(f"need more than {max(K_GRID)} subjects for k={max(K_GRID)}, have {X_all.shape[0]}")

        pca = PCA(n_components=max(K_GRID)).fit(X_all)
        scores_all = pca.transform(X_all)

        # (a) PC identity vs mean glucose
        id_rows = []
        for i in range(N_PC_ID):
            row = [f"PC{i + 1}", f"{pca.explained_variance_ratio_[i]:.3f}", f"{r2(scores_all[:, i], glucose_all):.3f}"]
            row += [f"{r2(scores_all[groups == c, i], glucose_all[groups == c]):.3f}" for c in args.cohorts]
            id_rows.append(row)
            print("  ", row)

        # (b) top-k probe
        rows, task_scores = [], []
        offset = 0
        for c in args.cohorts:
            df = frames[c]
            n = len(df)
            pcs = scores_all[offset:offset + n]
            offset += n
            X_raw = np.stack(df["model_embedding"].values)
            X_hc = np.stack(df["hc_embedding"].values)
            for task in eh.COHORTS[c]["tasks"]:
                keep = df[task].notna().values
                y = df.loc[keep, task].astype(int).values
                if y.sum() < 3 or (len(y) - y.sum()) < 3:  # harness skip rule
                    continue
                scores = {f"k={k}": [eh.probe_task(pcs[keep, :k], y, seed=s)[0] for s in args.seeds]
                          for k in K_GRID}
                scores["raw 128-D"] = [eh.probe_task(X_raw[keep], y, seed=s)[0] for s in args.seeds]
                scores["control"] = [eh.probe_task(X_hc[keep], y, seed=s)[0] for s in args.seeds]
                task_scores.append(scores)
                rows.append([c, task, str(len(y))] + [fmt(scores[a]) for a in ARMS])
                print("  ", rows[-1])

        per_seed = {a: [np.mean([t[a][i] for t in task_scores]) for i in range(len(args.seeds))] for a in ARMS}
        wins = {a: sum(np.mean(t[a]) > np.mean(t["control"]) for t in task_scores) for a in ARMS[:-1]}
        mean_row = ["**all**", f"**{len(task_scores)}-task mean**", ""] + [fmt(per_seed[a]) for a in ARMS]
        wins_row = ["", "wins vs control", ""] + [f"{wins[a]}/{len(task_scores)}" for a in ARMS[:-1]] + [""]
        summary[ckpt_path] = per_seed
        print("  ", mean_row)

        cum = np.cumsum(pca.explained_variance_ratio_)
        sections.append(
            f"## `{ckpt_path}` (epoch {epoch})\n\n"
            f"PCA on {X_all.shape[0]} eval subjects; cumulative variance at k = "
            + ", ".join(f"{k}: {cum[k - 1]:.4f}" for k in K_GRID) + ".\n\n"
            "### (a) PC identity: R² with per-subject mean glucose\n\n"
            + table(["PC", "Variance share", "R² pooled"] + [f"R² {c}" for c in args.cohorts], id_rows)
            + "\n\n### (b) Top-k PC probe\n\n"
            + table(["Cohort", "Task", "N"] + ARMS, rows + [mean_row, wins_row])
        )

    across = [[a] + [fmt(summary[c][a]) for c in args.checkpoints]
              + [f"{np.mean([np.mean(summary[c][a]) for c in args.checkpoints]):.3f}"] for a in ARMS]
    report = (
        "# Embedding rank diagnostics: PC identity and top-k probe\n\n"
        f"- Script: `scripts/diag_rank.py`\n"
        f"- Checkpoints: {', '.join(f'`{c}`' for c in args.checkpoints)}\n"
        f"- Pretrain shards (leakage guard): {', '.join(f'`{s}`' for s in args.pretrain_shards)}\n"
        f"- Cohorts: {', '.join(args.cohorts)}; probe seeds: {args.seeds}; device: {device}\n"
        "- Subject embeddings: `eval_harness.embed_subjects` (harness baseline). Mean glucose: the control's "
        "first statistic (`eval_harness.handcrafted_features`).\n"
        "- PCA: one fit per checkpoint on all eval subjects of all cohorts together (unsupervised; it sees "
        "test-fold subjects). R² = squared Pearson correlation of PC scores with mean glucose.\n"
        "- Probe: `eval_harness.probe_task` (StandardScaler + L2 logistic, C=1, balanced, StratifiedKFold(5)). "
        "Cells: PR AUC mean ± SD over probe seeds; the task-mean row averages tasks within each seed first. "
        "k=128 is the full rotation (whitened after standardization), not the raw baseline.\n\n"
        "## Summary: task-mean PR AUC per checkpoint\n\n"
        + table(["Arm"] + [f"`{Path(c).parent.name}`" for c in args.checkpoints] + ["Mean"], across)
        + "\n\n" + "\n\n".join(sections) + "\n"
    )
    out = eh.ROOT / args.out
    out.write_text(report)
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
