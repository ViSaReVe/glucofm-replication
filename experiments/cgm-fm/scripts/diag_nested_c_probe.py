#!/usr/bin/env python
"""
Nested-C probe diagnostic: does an unbiased, inner-CV choice of the logistic
regularization C change the embedding-vs-control comparison on all 12 tasks?

research/notes/proposal1_level_diagnostic.md found that on CGMacros diabetes
the embedding probe matches the control at C=0.01 but not at the harness's
C=1. That C was picked by looking at one task's outer-CV score, so it is not
an unbiased estimate. This script re-scores every task the harness scores
(eval_harness.run_cohort's selection: same cohorts, same NaN-label dropping,
same "< 3 positives or negatives" skip rule) with C chosen inside each outer
training fold.

For each checkpoint, task and probe seed, four arms:
  - embedding, C=1       (the harness probe; asserted equal to eval_harness.probe_task)
  - embedding, nested C
  - control,   C=1       (the harness control; asserted equal to eval_harness.probe_task)
  - control,   nested C
Outer CV is eval_harness.probe_task's: StratifiedKFold(5, shuffle,
random_state=seed), n_splits reduced by the same rule, StandardScaler fit on
the training fold, LogisticRegression(class_weight="balanced", max_iter=2000),
average precision per fold, mean over folds.
Nested C: inside each outer training fold, StratifiedKFold(min(3, minority
count), shuffle, random_state=seed) picks C from C_GRID by mean inner-fold
average precision (scaler refit on each inner training split; ties go to the
smaller C); the probe is then refit on the full outer training fold with that
C and scored on the outer test fold. The outer test fold never informs C.

Read-only with respect to the harness: it imports the harness's loaders,
embedder, control features, leakage guard and probe, and changes none of them.

Usage:
  python scripts/diag_nested_c_probe.py \\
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
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness as eh  # noqa: E402

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
INNER_SPLITS = 3
DEFAULT_COHORTS = ["cgmacros", "shanghai", "hall"]
EXPECTED_TASKS = 12  # with DEFAULT_COHORTS
ARMS = ["emb C=1", "emb nested", "ctrl C=1", "ctrl nested"]


def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, C: float) -> np.ndarray:
    """The harness's per-fold probe with a configurable C."""
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    clf.fit(scaler.transform(X_train), y_train)
    return clf.predict_proba(scaler.transform(X_test))[:, 1]


def choose_c(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    """C from C_GRID with the best mean inner-fold average precision on (X, y)."""
    k = min(INNER_SPLITS, int(y.sum()), int(len(y) - y.sum()))
    if k < 2:
        raise ValueError(f"inner CV needs >= 2 of each class, got {int(y.sum())}/{len(y)} positive")
    splits = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y))
    mean_ap = []
    for C in C_GRID:
        aps = [average_precision_score(y[te], fit_predict(X[tr], y[tr], X[te], C)) for tr, te in splits]
        mean_ap.append(float(np.mean(aps)))
    return C_GRID[int(np.argmax(mean_ap))]  # first maximum: ties go to the smaller C


def outer_ap(X: np.ndarray, y: np.ndarray, seed: int, nested: bool) -> tuple[float, list[float]]:
    """eval_harness.probe_task's outer CV at C=1, or with C chosen by inner CV per
    outer training fold. Returns (mean AP over outer folds, C used per fold)."""
    n_splits = 5
    if y.sum() < n_splits or (len(y) - y.sum()) < n_splits:
        n_splits = max(2, min(y.sum(), len(y) - y.sum()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores, chosen = [], []
    for train_idx, test_idx in skf.split(X, y):
        C = choose_c(X[train_idx], y[train_idx], seed) if nested else 1.0
        prob = fit_predict(X[train_idx], y[train_idx], X[test_idx], C)
        scores.append(float(average_precision_score(y[test_idx], prob)))
        chosen.append(C)
    return float(np.mean(scores)), chosen


def load_model(path: str, device) -> tuple[eh.GlucoFMStyleJEPA, dict]:
    model = eh.GlucoFMStyleJEPA().to(device)
    ckpt = torch.load(eh.ROOT / path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def harness_tasks(model, device, cohorts: list[str], hc: dict, labels: dict) -> list[dict]:
    """The tasks eval_harness.run_cohort scores, with its NaN dropping and skip rule."""
    tasks = []
    for c in cohorts:
        emb = eh.embed_subjects(model, eh.ROOT / eh.COHORTS[c]["shard"], device)
        df = eh.align_cohort_frames(emb, hc[c], labels[c], c)
        X_emb = np.stack(df["model_embedding"].values)
        X_hc = np.stack(df["hc_embedding"].values)
        for task in eh.COHORTS[c]["tasks"]:
            keep = df[task].notna().values
            y = df.loc[keep, task].astype(int).values
            if y.sum() < 3 or (len(y) - y.sum()) < 3:
                print(f"  {c}/{task} skipped -- too few positives/negatives ({int(y.sum())}/{len(y)})")
                continue
            tasks.append({"cohort": c, "task": task, "y": y, "emb": X_emb[keep], "ctrl": X_hc[keep]})
    return tasks


def ms(x) -> str:
    return f"{np.mean(x):.3f} ± {np.std(x):.3f}"


def c_counts(cs: list[float]) -> str:
    n = Counter(cs)
    return ", ".join(f"{C:g}: {n[C]}" for C in C_GRID if n[C])


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--pretrain-shards", nargs="+", required=True,
                    help="shards the checkpoints were pretrained on; same leakage guard as the harness")
    ap.add_argument("--cohorts", nargs="+", default=DEFAULT_COHORTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    ap.add_argument("--out", default="research/notes/nested_c_probe.md")
    args = ap.parse_args()

    shard_paths = eh.check_no_pretrain_overlap(args.pretrain_shards, args.cohorts)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    hc = {c: eh.handcrafted_features(eh.ROOT / eh.COHORTS[c]["shard"]) for c in args.cohorts}
    labels = {c: eh.COHORTS[c]["labels"]() for c in args.cohorts}
    sections, summary = [], {}
    for ckpt_path in args.checkpoints:
        model, ckpt = load_model(ckpt_path, device)
        print(f"\n=== {ckpt_path} (epoch {ckpt['epoch']}) ===")
        eh.warn_on_ckpt_shard_mismatch(ckpt, shard_paths)
        tasks = harness_tasks(model, device, args.cohorts, hc, labels)
        if args.cohorts == DEFAULT_COHORTS and len(tasks) != EXPECTED_TASKS:
            raise SystemExit(f"expected {EXPECTED_TASKS} harness tasks, got {len(tasks)}")

        # scores[arm][task_i][seed_i]; chosen[arm] = C per (task, seed, outer fold)
        scores = {arm: [] for arm in ARMS}
        chosen = {"emb nested": [], "ctrl nested": []}
        task_chosen = []
        for t in tasks:
            per_arm = {arm: [] for arm in ARMS}
            t_chosen = {"emb nested": [], "ctrl nested": []}
            for s in args.seeds:
                for feat in ("emb", "ctrl"):
                    X, y = t[feat], t["y"]
                    ap1, _ = outer_ap(X, y, s, nested=False)
                    # local C=1 probe must reproduce the harness probe exactly
                    assert np.isclose(ap1, eh.probe_task(X, y, seed=s)[0]), \
                        f"probe mismatch: {t['cohort']}/{t['task']} {feat} seed {s}"
                    apn, cs = outer_ap(X, y, s, nested=True)
                    per_arm[f"{feat} C=1"].append(ap1)
                    per_arm[f"{feat} nested"].append(apn)
                    t_chosen[f"{feat} nested"] += cs
            for arm in ARMS:
                scores[arm].append(per_arm[arm])
            for arm in chosen:
                chosen[arm] += t_chosen[arm]
            task_chosen.append(t_chosen)
            print(f"  {t['cohort']:9s} {t['task']:20s} "
                  + "  ".join(f"{arm} {ms(per_arm[arm])}" for arm in ARMS))

        # 12-task mean: per seed, mean over tasks; then mean ± SD over seeds
        task_mean = {arm: np.mean(np.array(scores[arm]), axis=0) for arm in ARMS}
        seed_mean = {arm: np.mean(np.array(scores[arm]), axis=1) for arm in ARMS}  # per task
        wins = {
            "emb C=1 vs ctrl C=1": int((seed_mean["emb C=1"] > seed_mean["ctrl C=1"]).sum()),
            "emb nested vs ctrl nested": int((seed_mean["emb nested"] > seed_mean["ctrl nested"]).sum()),
            "emb nested vs ctrl C=1": int((seed_mean["emb nested"] > seed_mean["ctrl C=1"]).sum()),
        }
        summary[ckpt_path] = {"task_mean": task_mean, "wins": wins, "n_tasks": len(tasks)}
        print("  12-task mean: " + "  ".join(f"{arm} {ms(task_mean[arm])}" for arm in ARMS))
        print("  wins: " + ", ".join(f"{k} {v}/{len(tasks)}" for k, v in wins.items()))

        task_rows = [[t["cohort"], t["task"], str(len(t["y"])), str(int(t["y"].sum()))]
                     + [ms(scores[arm][i]) for arm in ARMS] for i, t in enumerate(tasks)]
        task_rows.append(["**mean**", f"{len(tasks)} tasks", "", ""] + [f"**{ms(task_mean[arm])}**" for arm in ARMS])
        win_rows = [[k, f"{v}/{len(tasks)}"] for k, v in wins.items()]
        c_rows = [[f"{C:g}"] + [str(Counter(chosen[arm])[C]) for arm in chosen] for C in C_GRID]
        c_task_rows = [[t["cohort"], t["task"], c_counts(tc["emb nested"]), c_counts(tc["ctrl nested"])]
                       for t, tc in zip(tasks, task_chosen)]
        sections.append(
            f"## `{ckpt_path}` (epoch {ckpt['epoch']})\n\n"
            f"### PR AUC per task, mean ± SD over {len(args.seeds)} probe seeds\n\n"
            + table(["Cohort", "Task", "N", "N pos"] + ARMS, task_rows)
            + "\n\n### Wins vs control (task count, by seed-mean PR AUC)\n\n"
            + table(["Comparison", "Wins"], win_rows)
            + "\n\n### Chosen C, counted over (task, seed, outer fold)\n\n"
            + table(["C", "emb nested", "ctrl nested"], c_rows)
            + "\n\n### Chosen C per task, counted over (seed, outer fold)\n\n"
            + table(["Cohort", "Task", "emb nested", "ctrl nested"], c_task_rows)
        )

    across = [[arm] + [ms(summary[c]["task_mean"][arm]) for c in args.checkpoints] for arm in ARMS]
    across += [[f"wins: {k}"] + [f"{summary[c]['wins'][k]}/{summary[c]['n_tasks']}" for c in args.checkpoints]
               for k in next(iter(summary.values()))["wins"]]
    shard_strs = [str(p.relative_to(eh.ROOT)) if p.is_relative_to(eh.ROOT) else str(p) for p in shard_paths]
    report = (
        "# Nested-C linear probe: embedding vs control on all harness tasks\n\n"
        f"- Script: `scripts/diag_nested_c_probe.py`\n"
        f"- Checkpoints: {', '.join(f'`{c}`' for c in args.checkpoints)}\n"
        f"- Pretrain shards (leakage guard): {', '.join(f'`{s}`' for s in shard_strs)}\n"
        f"- Cohorts: {', '.join(args.cohorts)}; probe seeds: {args.seeds}; device: {device}\n"
        "- Outer CV: `eval_harness.probe_task` (StratifiedKFold(5, shuffle, random_state=seed), "
        "reduced k for small classes; StandardScaler on the training fold; L2 logistic, "
        "class_weight balanced, max_iter 2000; average precision per fold, mean over folds).\n"
        f"- Nested C: grid {C_GRID}, chosen per outer training fold by "
        f"StratifiedKFold(min({INNER_SPLITS}, minority count), shuffle, random_state=seed) mean average "
        "precision, ties to the smaller C; refit on the full outer training fold.\n"
        "- The C=1 arms are asserted equal to `eval_harness.probe_task` for every task and every seed.\n"
        "- ± is the population SD over probe seeds. The task mean is taken per seed, then summarized over seeds. "
        "Wins count tasks where the embedding arm's seed-mean exceeds the control arm's.\n\n"
        "## Summary: task-mean PR AUC per checkpoint\n\n"
        + table(["Arm"] + [f"`{Path(c).parent.name}`" for c in args.checkpoints], across)
        + "\n\n" + "\n\n".join(sections) + "\n"
    )
    out = eh.ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
