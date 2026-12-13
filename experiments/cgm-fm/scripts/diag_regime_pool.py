#!/usr/bin/env python
"""
Regime-aware pooling diagnostic (Proposal 2, first pass; see
research/notes/architecture-diagnosis.md, Tier 1): is the 24-hour mean over
tokens the bottleneck?

For each frozen checkpoint, take the 48 contextualized target-encoder tokens of
every eval-cohort day (24 hours x 2 streams; token t < 24 is the state stream
at hour t, token 24 + t the event stream at hour t) and pool them three ways:
  a. baseline:      mean over all 48 tokens -> 128-D (equal to
                    GlucoFMStyleJEPA.encode; checked against
                    eval_harness.embed_subjects, the run aborts otherwise)
  b. windowed:      mean over each 6-hour window (00-06, 06-12, 12-18, 18-24),
                    both streams, concatenated -> 512-D
  c. windowed+PCA:  (b) reduced to 32-D by PCA fit on every eval-cohort day of
                    that checkpoint (unsupervised, no labels; it does see the
                    days of subjects that later land in test folds)
Days go to subjects by an unweighted mean (harness behavior). Each variant is
probed on the 12 tasks with the harness probe (eval_harness.probe_task: L2
logistic, C=1, class_weight balanced, StratifiedKFold(5)) over probe seeds
0-9. The 6-stat control is probed the same way as a reference.

Read-only with respect to the harness: it imports the harness's loaders,
control features, alignment, leakage guard and probe, and changes none of them.

Usage:
  python scripts/diag_regime_pool.py \\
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
import pandas as pd
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness as eh  # noqa: E402
from cgmfm.data import NUM_PATCHES  # noqa: E402

WINDOWS = [(0, 6), (6, 12), (12, 18), (18, 24)]  # hour ranges, end exclusive
VARIANTS = ["baseline (128-D)", "windowed (512-D)", "windowed+PCA (32-D)"]
PCA_DIM = 32


def day_tokens(model, shard_path: Path, device) -> tuple[np.ndarray, np.ndarray]:
    """(subject_id per day, contextualized tokens (n_days, 48, H)) -- the same
    normalization, batching and target encoder as eval_harness.embed_subjects."""
    arr = np.load(shard_path, allow_pickle=True)
    values, mask, subject_id = arr["values"], arr["mask"], arr["subject_id"]
    values_norm = np.where(mask, (values - 120.0) / 40.0, 0.0)
    out = []
    batch = 256
    with torch.no_grad():
        for i in range(0, len(values_norm), batch):
            v = torch.from_numpy(values_norm[i:i + batch]).float().to(device)
            m = torch.from_numpy(mask[i:i + batch]).bool().to(device)
            tokens = model.target_encoder.embed_tokens(v, m)
            out.append(model.target_encoder.encoder(tokens).cpu().numpy())
    return np.asarray(subject_id), np.concatenate(out)


def pool_baseline(tok: np.ndarray) -> np.ndarray:
    return tok.mean(axis=1)


def pool_windows(tok: np.ndarray) -> np.ndarray:
    parts = []
    for start, end in WINDOWS:
        idx = list(range(start, end)) + list(range(NUM_PATCHES + start, NUM_PATCHES + end))
        parts.append(tok[:, idx, :].mean(axis=1))
    return np.concatenate(parts, axis=1)


def subject_mean(day_vecs: np.ndarray, sids: np.ndarray) -> pd.DataFrame:
    """Unweighted mean of day vectors per subject (eval_harness.embed_subjects behavior)."""
    rows = []
    for sid in dict.fromkeys(sids):
        sel = sids == sid
        rows.append({"subject": str(sid), "embedding": day_vecs[sel].mean(axis=0), "n_days": int(sel.sum())})
    return pd.DataFrame(rows)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--pretrain-shards", nargs="+", required=True,
                    help="shards the checkpoints were pretrained on; same leakage guard as the harness")
    ap.add_argument("--cohorts", nargs="+", default=["cgmacros", "shanghai", "hall"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    ap.add_argument("--out", default="research/notes/regime_pool.md")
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

        # day-level pooled vectors per cohort; PCA is fit on every eval day of this checkpoint
        days = {c: day_tokens(model, shards[c], device) for c in args.cohorts}
        windowed = {c: pool_windows(tok) for c, (_, tok) in days.items()}
        pca = PCA(n_components=PCA_DIM).fit(np.concatenate(list(windowed.values())))
        day_vecs = {c: {VARIANTS[0]: pool_baseline(days[c][1]),
                        VARIANTS[1]: windowed[c],
                        VARIANTS[2]: pca.transform(windowed[c])} for c in args.cohorts}

        rows, per_seed_means = [], {v: [] for v in VARIANTS + ["control"]}
        task_scores = []  # (cohort, task, n, {variant: [scores]})
        for c in args.cohorts:
            subj = {v: subject_mean(day_vecs[c][v], days[c][0]) for v in VARIANTS}

            # baseline must equal the harness embedding exactly (up to float noise)
            ref = eh.embed_subjects(model, shards[c], device).set_index("subject")["embedding"]
            mine = subj[VARIANTS[0]].set_index("subject")["embedding"]
            assert set(ref.index) == set(mine.index), f"{c}: subject sets differ from harness"
            assert all(np.allclose(ref[s], mine[s], rtol=1e-4, atol=1e-5) for s in ref.index), \
                f"{c}: baseline pooling differs from eval_harness.embed_subjects"

            frames = {v: eh.align_cohort_frames(subj[v], hc[c], labels[c], c) for v in VARIANTS}
            base = frames[VARIANTS[0]]
            assert all(list(f["subject"]) == list(base["subject"]) for f in frames.values())
            for task in eh.COHORTS[c]["tasks"]:
                keep = base[task].notna().values
                y = base.loc[keep, task].astype(int).values
                if y.sum() < 3 or (len(y) - y.sum()) < 3:  # harness skip rule
                    continue
                scores = {}
                for v in VARIANTS:
                    X = np.stack(frames[v]["model_embedding"].values)[keep]
                    scores[v] = [eh.probe_task(X, y, seed=s)[0] for s in args.seeds]
                X_hc = np.stack(base["hc_embedding"].values)[keep]
                scores["control"] = [eh.probe_task(X_hc, y, seed=s)[0] for s in args.seeds]
                task_scores.append((c, task, len(y), scores))
                b = np.mean(scores[VARIANTS[0]])
                rows.append([c, task, str(len(y))] + [fmt(scores[v]) for v in VARIANTS]
                            + [f"{np.mean(scores[VARIANTS[1]]) - b:+.3f}", f"{np.mean(scores[VARIANTS[2]]) - b:+.3f}",
                               fmt(scores["control"])])
                print("  ", rows[-1])

        # task-mean per probe seed, then mean/SD over seeds
        for v in VARIANTS + ["control"]:
            per_seed_means[v] = [np.mean([t[3][v][i] for t in task_scores]) for i in range(len(args.seeds))]
        wins = {v: sum(np.mean(t[3][v]) > np.mean(t[3]["control"]) for t in task_scores) for v in VARIANTS}
        b_mean = np.mean(per_seed_means[VARIANTS[0]])
        mean_row = ["**all**", f"**{len(task_scores)}-task mean**", ""] + \
            [fmt(per_seed_means[v]) for v in VARIANTS] + \
            [f"{np.mean(per_seed_means[VARIANTS[1]]) - b_mean:+.3f}",
             f"{np.mean(per_seed_means[VARIANTS[2]]) - b_mean:+.3f}", fmt(per_seed_means["control"])]
        summary[ckpt_path] = {"means": per_seed_means, "wins": wins, "pca_var": pca.explained_variance_ratio_.sum()}
        print("  ", mean_row, "wins", wins)

        sections.append(
            f"## `{ckpt_path}` (epoch {epoch})\n\n"
            f"PCA: {PCA_DIM} components keep {pca.explained_variance_ratio_.sum():.3f} of the windowed variance "
            f"(fit on {sum(len(w) for w in windowed.values())} eval days).\n\n"
            + table(["Cohort", "Task", "N"] + VARIANTS + ["Δ windowed", "Δ windowed+PCA", "control"],
                    rows + [mean_row])
            + "\n\nWins vs control (seed-mean): "
            + ", ".join(f"{v} {wins[v]}/{len(task_scores)}" for v in VARIANTS)
        )

    across = [[v] + [fmt(summary[c]["means"][v]) for c in args.checkpoints]
              + [f"{np.mean([np.mean(summary[c]['means'][v]) for c in args.checkpoints]):.3f}"]
              for v in VARIANTS + ["control"]]
    report = (
        "# Regime-aware pooling diagnostic (Proposal 2, first pass)\n\n"
        f"- Script: `scripts/diag_regime_pool.py`\n"
        f"- Checkpoints: {', '.join(f'`{c}`' for c in args.checkpoints)}\n"
        f"- Pretrain shards (leakage guard): {', '.join(f'`{s}`' for s in args.pretrain_shards)}\n"
        f"- Cohorts: {', '.join(args.cohorts)}; probe seeds: {args.seeds}; device: {device}\n"
        "- Windows: hours 00-06, 06-12, 12-18, 18-24, each the mean of its state and event tokens.\n"
        f"- PCA: {PCA_DIM} components, fit per checkpoint on every eval-cohort day's windowed vector "
        "(unsupervised; it sees test-fold subjects' days).\n"
        "- Probe: `eval_harness.probe_task` (L2 logistic, C=1, balanced, StratifiedKFold(5)). "
        "Baseline pooling asserted equal to `eval_harness.embed_subjects`.\n"
        "- Cells: PR AUC mean ± SD over probe seeds; the task-mean row averages tasks within each seed first.\n\n"
        "## Summary: task-mean PR AUC per checkpoint\n\n"
        + table(["Variant"] + [f"`{Path(c).parent.name}`" for c in args.checkpoints] + ["Mean"], across)
        + "\n\n" + "\n\n".join(sections) + "\n"
    )
    out = eh.ROOT / args.out
    out.write_text(report)
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
