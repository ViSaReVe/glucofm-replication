#!/usr/bin/env python
"""
Multi-day aggregation diagnostic and embedding health check.

For each frozen checkpoint, take the validated per-day embedding
(GlucoFMStyleJEPA.encode: mean over the 48 tokens, 128-D) of every eval-cohort
day, and form the subject vector three ways:
  a. mean:  unweighted mean over the subject's days (harness behavior;
            asserted equal to eval_harness.embed_subjects, the run aborts
            otherwise)
  b. max:   per-dimension max over the subject's days
  c. top-3: mean over the subject's 3 days with the highest mean glucose
            (all days when a subject has fewer than 3)
Each variant is probed on the 12 tasks with the harness probe
(eval_harness.probe_task: L2 logistic, C=1, class_weight balanced,
StratifiedKFold(5)) over probe seeds 0-9; the 6-stat control is probed the
same way as a reference.

Embedding health, on the baseline (mean) subject embeddings and on the day
embeddings: effective rank as the participation ratio of the covariance
eigenvalues, (sum l)^2 / sum l^2; components needed for 90% and 99% of the
variance; and the distribution of per-dimension standard deviations.

Read-only with respect to the harness: it imports the harness's loaders,
control features, alignment, leakage guard and probe, and changes none of them.

Usage:
  python scripts/diag_day_agg.py \\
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness as eh  # noqa: E402

VARIANTS = ["mean (baseline)", "max", "top-3 glucose days"]
TOP_K = 3


def day_embeddings(model, shard_path: Path, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(subject_id per day, encode() output per day (n_days, 128), mean observed
    glucose per day in mg/dL) -- same normalization and batching as
    eval_harness.embed_subjects."""
    arr = np.load(shard_path, allow_pickle=True)
    values, mask, subject_id = arr["values"], arr["mask"], arr["subject_id"]
    values_norm = np.where(mask, (values - 120.0) / 40.0, 0.0)
    out = []
    batch = 256
    with torch.no_grad():
        for i in range(0, len(values_norm), batch):
            v = torch.from_numpy(values_norm[i:i + batch]).float().to(device)
            m = torch.from_numpy(mask[i:i + batch]).bool().to(device)
            out.append(model.encode(v, m).cpu().numpy())
    observed = mask.sum(axis=1)
    if (observed == 0).any():
        raise SystemExit(f"{shard_path.name}: {int((observed == 0).sum())} days have no observed readings")
    day_glucose = np.where(mask, values, 0.0).sum(axis=1) / observed
    return np.asarray(subject_id), np.concatenate(out), day_glucose


def aggregate(day_vecs: np.ndarray, sids: np.ndarray, day_glucose: np.ndarray) -> dict[str, pd.DataFrame]:
    rows = {v: [] for v in VARIANTS}
    for sid in dict.fromkeys(sids):
        sel = np.flatnonzero(sids == sid)
        vecs = day_vecs[sel]
        top = sel[np.argsort(-day_glucose[sel], kind="stable")[:TOP_K]]
        for v, vec in zip(VARIANTS, [vecs.mean(axis=0), vecs.max(axis=0), day_vecs[top].mean(axis=0)]):
            rows[v].append({"subject": str(sid), "embedding": vec, "n_days": len(sel)})
    return {v: pd.DataFrame(r) for v, r in rows.items()}


def health(X: np.ndarray) -> dict:
    """Participation-ratio effective rank, components for 90/99% variance,
    per-dimension std quantiles."""
    eig = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False))[::-1], 0.0, None)
    cum = np.cumsum(eig) / eig.sum()
    std = X.std(axis=0)
    return {"n": len(X), "pr": eig.sum() ** 2 / (eig ** 2).sum(),
            "k90": int(np.searchsorted(cum, 0.90) + 1), "k99": int(np.searchsorted(cum, 0.99) + 1),
            "std_min": std.min(), "std_med": np.median(std), "std_max": std.max(),
            "std_ratio": std.max() / max(std.min(), 1e-12)}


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
    ap.add_argument("--out", default="research/notes/day_agg.md")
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

        rows, task_scores = [], []
        health_rows, subj_base_all, day_all = [], [], []
        for c in args.cohorts:
            sids, day_vecs, day_glucose = day_embeddings(model, shards[c], device)
            subj = aggregate(day_vecs, sids, day_glucose)

            # baseline must equal the harness embedding (up to float noise)
            ref = eh.embed_subjects(model, shards[c], device).set_index("subject")["embedding"]
            mine = subj[VARIANTS[0]].set_index("subject")["embedding"]
            assert set(ref.index) == set(mine.index), f"{c}: subject sets differ from harness"
            assert all(np.allclose(ref[s], mine[s], rtol=1e-4, atol=1e-5) for s in ref.index), \
                f"{c}: mean aggregation differs from eval_harness.embed_subjects"

            X_base = np.stack(subj[VARIANTS[0]]["embedding"].values)
            subj_base_all.append(X_base)
            day_all.append(day_vecs)
            for level, X in (("subjects", X_base), ("days", day_vecs)):
                h = health(X)
                health_rows.append([c, level, str(h["n"]), f"{h['pr']:.1f}", str(h["k90"]), str(h["k99"]),
                                    f"{h['std_min']:.4f}", f"{h['std_med']:.4f}", f"{h['std_max']:.4f}",
                                    f"{h['std_ratio']:.0f}"])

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
                task_scores.append(scores)
                b = np.mean(scores[VARIANTS[0]])
                rows.append([c, task, str(len(y))] + [fmt(scores[v]) for v in VARIANTS]
                            + [f"{np.mean(scores[v]) - b:+.3f}" for v in VARIANTS[1:]] + [fmt(scores["control"])])
                print("  ", rows[-1])

        for level, X in (("subjects", np.vstack(subj_base_all)), ("days", np.vstack(day_all))):
            h = health(X)
            health_rows.append(["all cohorts", level, str(h["n"]), f"{h['pr']:.1f}", str(h["k90"]), str(h["k99"]),
                                f"{h['std_min']:.4f}", f"{h['std_med']:.4f}", f"{h['std_max']:.4f}",
                                f"{h['std_ratio']:.0f}"])

        # task-mean per probe seed, then mean/SD over seeds
        per_seed = {v: [np.mean([t[v][i] for t in task_scores]) for i in range(len(args.seeds))]
                    for v in VARIANTS + ["control"]}
        wins = {v: sum(np.mean(t[v]) > np.mean(t["control"]) for t in task_scores) for v in VARIANTS}
        b_mean = np.mean(per_seed[VARIANTS[0]])
        mean_row = ["**all**", f"**{len(task_scores)}-task mean**", ""] + [fmt(per_seed[v]) for v in VARIANTS] \
            + [f"{np.mean(per_seed[v]) - b_mean:+.3f}" for v in VARIANTS[1:]] + [fmt(per_seed["control"])]
        summary[ckpt_path] = {"means": per_seed, "wins": wins}
        print("  ", mean_row, "wins", wins)
        for row in health_rows:
            print("  health", row)

        sections.append(
            f"## `{ckpt_path}` (epoch {epoch})\n\n"
            "### Probe, by day-to-subject aggregation\n\n"
            + table(["Cohort", "Task", "N"] + VARIANTS + ["Δ max", "Δ top-3", "control"], rows + [mean_row])
            + "\n\nWins vs control (seed-mean): "
            + ", ".join(f"{v} {wins[v]}/{len(task_scores)}" for v in VARIANTS)
            + "\n\n### Embedding health (baseline embeddings)\n\n"
            + table(["Cohort", "Level", "N", "Effective rank (PR)", "PCs for 90%", "PCs for 99%",
                     "Dim std min", "Dim std median", "Dim std max", "Max/min std"], health_rows)
        )

    across = [[v] + [fmt(summary[c]["means"][v]) for c in args.checkpoints]
              + [f"{np.mean([np.mean(summary[c]['means'][v]) for c in args.checkpoints]):.3f}"]
              for v in VARIANTS + ["control"]]
    report = (
        "# Multi-day aggregation diagnostic and embedding health check\n\n"
        f"- Script: `scripts/diag_day_agg.py`\n"
        f"- Checkpoints: {', '.join(f'`{c}`' for c in args.checkpoints)}\n"
        f"- Pretrain shards (leakage guard): {', '.join(f'`{s}`' for s in args.pretrain_shards)}\n"
        f"- Cohorts: {', '.join(args.cohorts)}; probe seeds: {args.seeds}; device: {device}\n"
        "- Day embedding: `GlucoFMStyleJEPA.encode` (48-token mean, 128-D). Subject variants: mean over days "
        "(asserted equal to `eval_harness.embed_subjects`), per-dimension max over days, and mean of the "
        f"{TOP_K} days with the highest mean observed glucose (all days if fewer than {TOP_K}).\n"
        "- Probe: `eval_harness.probe_task` (L2 logistic, C=1, balanced, StratifiedKFold(5)). "
        "Cells: PR AUC mean ± SD over probe seeds; the task-mean row averages tasks within each seed first.\n"
        "- Health: effective rank = participation ratio (sum λ)² / sum λ² of the covariance eigenvalues; "
        "per-dimension std on raw (unstandardized) embeddings. With N rows the rank cannot exceed N-1, "
        "so per-cohort subject-level values are capped (44 for CGMacros); the day-level rows are not.\n\n"
        "## Summary: task-mean PR AUC per checkpoint\n\n"
        + table(["Variant"] + [f"`{Path(c).parent.name}`" for c in args.checkpoints] + ["Mean"], across)
        + "\n\n" + "\n\n".join(sections) + "\n"
    )
    out = eh.ROOT / args.out
    out.write_text(report)
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
