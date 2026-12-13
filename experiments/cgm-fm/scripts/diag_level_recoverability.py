#!/usr/bin/env python
"""
Proposal 1 diagnostic (research/notes/architecture-diagnosis.md, section 3,
item 0c): does the frozen embedding carry the glycemic level that the control
statistics expose, and can the probe use it?

For each checkpoint:
  (a) Recoverability: out-of-fold R^2 of each of the 6 control statistics
      (eval_harness.handcrafted_features: mean, SD, CV, %<70, %70-180, %>180,
      pooled across a subject's days) from the 128-D subject embedding
      (eval_harness.embed_subjects), over every subject of the given cohorts.
      Ridge regression with alpha chosen inside each training fold: with
      p=128 and ~170 training subjects, plain least squares overfits.
      R^2 is reported pooled and within each cohort (the within-cohort number
      gives no credit for between-cohort level shifts).
  (b, c) CGMacros diabetes, three arms -- embedding (128-D), control stats
      (6-D), concatenation (134-D) -- with the harness probe protocol
      (StandardScaler + L2 logistic, C=1, class_weight="balanced",
      StratifiedKFold(5)), over probe seeds 0-9. Seed 0 equals the harness.
  (d) Embedding arm with logistic C in {0.01, 0.1, 1, 10, 100}, same seeds.

Read-only with respect to the harness: it imports the harness's loaders,
embedder, control features, leakage guard and probe, and changes none of them.

Usage:
  python scripts/diag_level_recoverability.py \\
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
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness as eh  # noqa: E402

STAT_NAMES = ["mean", "SD", "CV", "%<70", "%70-180", "%>180"]  # order of handcrafted_features
RIDGE_ALPHAS = np.logspace(-3, 4, 15)
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def probe_ap(X: np.ndarray, y: np.ndarray, seed: int, C: float = 1.0) -> float:
    """eval_harness.probe_task with a configurable C; identical otherwise."""
    n_splits = 5
    if y.sum() < n_splits or (len(y) - y.sum()) < n_splits:
        n_splits = max(2, min(y.sum(), len(y) - y.sum()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, test_idx in skf.split(X, y):
        scaler = StandardScaler().fit(X[train_idx])
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(scaler.transform(X[train_idx]), y[train_idx])
        prob = clf.predict_proba(scaler.transform(X[test_idx]))[:, 1]
        scores.append(float(average_precision_score(y[test_idx], prob)))
    return float(np.mean(scores))


def oof_r2(X: np.ndarray, Y: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict:
    """Out-of-fold ridge predictions of each column of Y from X; R^2 pooled and per group."""
    pred = np.zeros_like(Y)
    for train_idx, test_idx in KFold(n_splits=5, shuffle=True, random_state=seed).split(X):
        scaler = StandardScaler().fit(X[train_idx])
        for j in range(Y.shape[1]):
            reg = RidgeCV(alphas=RIDGE_ALPHAS).fit(scaler.transform(X[train_idx]), Y[train_idx, j])
            pred[test_idx, j] = reg.predict(scaler.transform(X[test_idx]))
    out = {"pooled": [r2_score(Y[:, j], pred[:, j]) for j in range(Y.shape[1])]}
    for g in sorted(set(groups)):
        sel = groups == g
        out[g] = [r2_score(Y[sel, j], pred[sel, j]) for j in range(Y.shape[1])]
    return out


def load_model(path: str, device) -> tuple[eh.GlucoFMStyleJEPA, int]:
    model = eh.GlucoFMStyleJEPA().to(device)
    ckpt = torch.load(eh.ROOT / path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, int(ckpt["epoch"])


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--pretrain-shards", nargs="+", required=True,
                    help="shards the checkpoints were pretrained on; same leakage guard as the harness")
    ap.add_argument("--cohorts", nargs="+", default=["cgmacros", "shanghai", "hall"],
                    help="cohorts pooled for the R^2 recoverability check")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    ap.add_argument("--out", default="research/notes/proposal1_level_diagnostic.md")
    args = ap.parse_args()
    if "cgmacros" not in args.cohorts:
        raise SystemExit("--cohorts must include cgmacros (the 3-way diabetes probe runs on it)")

    eh.check_no_pretrain_overlap(args.pretrain_shards, args.cohorts)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    hc = {c: eh.handcrafted_features(eh.ROOT / eh.COHORTS[c]["shard"]) for c in args.cohorts}
    cgm_labels = eh.load_cgmacros_labels()
    sections = []
    summary = {}
    for ckpt_path in args.checkpoints:
        model, epoch = load_model(ckpt_path, device)
        print(f"\n=== {ckpt_path} (epoch {epoch}) ===")

        # (a) recoverability over all subjects of the given cohorts
        X_parts, Y_parts, groups = [], [], []
        for c in args.cohorts:
            emb = eh.embed_subjects(model, eh.ROOT / eh.COHORTS[c]["shard"], device)
            df = emb.merge(hc[c].rename(columns={"embedding": "stats"}), on="subject", validate="one_to_one")
            X_parts.append(np.stack(df["embedding"].values))
            Y_parts.append(np.stack(df["stats"].values))
            groups += [c] * len(df)
            if c == "cgmacros":
                cgm_emb = emb
        r2 = oof_r2(np.vstack(X_parts), np.vstack(Y_parts), np.array(groups))
        r2_rows = [[k, str(int((np.array(groups) == k).sum()) if k != "pooled" else len(groups))]
                   + [f"{v:.3f}" for v in vals] for k, vals in r2.items()]
        for row in r2_rows:
            print("  R2", row)

        # (b, c, d) CGMacros diabetes
        df = eh.align_cohort_frames(cgm_emb, hc["cgmacros"], cgm_labels, "cgmacros")
        keep = df["diabetes"].notna().values
        y = df.loc[keep, "diabetes"].astype(int).values
        X_emb = np.stack(df["model_embedding"].values)[keep]
        X_hc = np.stack(df["hc_embedding"].values)[keep]
        arms = {"embedding (128-D)": X_emb, "stats (6-D)": X_hc,
                "concat (134-D)": np.hstack([X_emb, X_hc])}

        # local probe must reproduce the harness probe exactly at C=1
        for name, X in arms.items():
            harness_ap = eh.probe_task(X, y, seed=args.seeds[0])[0]
            assert np.isclose(probe_ap(X, y, args.seeds[0]), harness_ap), f"probe mismatch on {name}"

        arm_scores = {name: [probe_ap(X, y, s) for s in args.seeds] for name, X in arms.items()}
        c_scores = {C: [probe_ap(X_emb, y, s, C=C) for s in args.seeds] for C in C_GRID}
        summary[ckpt_path] = {"arms": arm_scores, "C": c_scores}

        arm_rows = [[name, f"{s[0]:.3f}", f"{np.mean(s):.3f} ± {np.std(s):.3f}",
                     f"{min(s):.3f}-{max(s):.3f}"] for name, s in arm_scores.items()]
        c_rows = [[f"{C:g}", f"{np.mean(s):.3f} ± {np.std(s):.3f}"] for C, s in c_scores.items()]
        for row in arm_rows + c_rows:
            print("  ", row)

        sections.append(
            f"## `{ckpt_path}` (epoch {epoch})\n\n"
            f"### (a) R² of control statistics from the 128-D embedding (out-of-fold ridge)\n\n"
            + table(["Subjects", "N"] + STAT_NAMES, r2_rows)
            + f"\n\n### (b, c) CGMacros diabetes, three arms (N={len(y)}, {int(y.sum())} positive)\n\n"
            + table(["Arm", "PR AUC, seed 0", f"Mean ± SD over {len(args.seeds)} seeds", "Range"], arm_rows)
            + "\n\n### (d) Embedding arm vs logistic C\n\n"
            + table(["C", f"PR AUC mean ± SD over {len(args.seeds)} seeds"], c_rows)
        )

    # across-checkpoint summary: mean of per-checkpoint seed means
    arm_names = list(next(iter(summary.values()))["arms"])
    across = [[name] + [f"{np.mean(summary[c]['arms'][name]):.3f}" for c in args.checkpoints]
              + [f"{np.mean([np.mean(summary[c]['arms'][name]) for c in args.checkpoints]):.3f}"]
              for name in arm_names]
    report = (
        "# Proposal 1: level recoverability and 3-way CGMacros diabetes probe\n\n"
        f"- Script: `scripts/diag_level_recoverability.py`\n"
        f"- Checkpoints: {', '.join(f'`{c}`' for c in args.checkpoints)}\n"
        f"- Pretrain shards (leakage guard): {', '.join(f'`{s}`' for s in args.pretrain_shards)}\n"
        f"- Cohorts for R²: {', '.join(args.cohorts)}; probe seeds: {args.seeds}; device: {device}\n"
        "- Probe protocol: StandardScaler + L2 logistic (class_weight balanced, max_iter 2000), "
        "StratifiedKFold(5, shuffle), average precision per fold, mean over folds. "
        "Asserted equal to `eval_harness.probe_task` at C=1, seed "
        f"{args.seeds[0]}, for every arm.\n\n"
        "## Summary: CGMacros diabetes PR AUC, seed-mean per checkpoint\n\n"
        + table(["Arm"] + [f"`{Path(c).parent.name}`" for c in args.checkpoints] + ["Mean"], across)
        + "\n\n" + "\n\n".join(sections) + "\n"
    )
    out = eh.ROOT / args.out
    out.write_text(report)
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
