#!/usr/bin/env python
"""
Hall obesity mechanism: why does Shanghai T2D pretraining raise Hall obesity
PR AUC? Eval-only on frozen checkpoints; no training.

For an A3 / A3+T2D checkpoint pair:
  (a) Per model, Hall subject embeddings (eval_harness.embed_subjects): Cohen's d
      of every dimension between obesity positives (BMI >= 30) and negatives,
      and Spearman correlations of the top dimensions with Hall clinical
      features (BMI, weight, mean/SD glucose, MAGE, A1C, FBG, insulin, SSPG,
      lipids, age).
  (b) Cross-model shift: the two models' dimensions do not correspond, so the
      T2D embedding is mapped onto the A3 embedding by orthogonal Procrustes
      (fit on all eval subjects of cgmacros, shanghai, hall, after centering).
      Report the alignment R^2, then the dimensions whose positive-vs-negative
      effect size changes most, with their clinical correlations.
  (c) Level vs smaller components: per model, PCA on all eval subjects; probe
      Hall obesity with the harness probe (eval_harness.probe_task) over probe
      seeds on PC1 only, PC1-2, PC2-5, PC2-10, PC1-10 and the raw 128-D
      embedding; R^2 of PC1-3 with mean glucose and BMI within Hall; and the
      correlation of the out-of-fold raw-embedding probe score with BMI and
      mean glucose.
Section (c) is also run on every pair given with --pairs, to check whether
the gain lives in PC1 (level) or in the smaller components.

Read-only with respect to the harness.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness as eh  # noqa: E402

COHORTS = ["cgmacros", "shanghai", "hall"]
CLINICAL = ["BMI", "Weight", "mean_glucose", "sd_glucose", "mage", "A1C", "FBG", "insulin", "SSPG",
            "Trg", "HDL", "LDL", "Age"]
PC_SETS = {"PC1": [0], "PC1-2": [0, 1], "PC2-5": [1, 2, 3, 4], "PC2-10": list(range(1, 10)),
           "PC1-10": list(range(10))}
TOP = 5


def load_model(path, device):
    model = eh.GlucoFMStyleJEPA().to(device)
    ckpt = torch.load(eh.ROOT / path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def hall_clinical() -> pd.DataFrame:
    con = sqlite3.connect(eh.ROOT / "data" / "raw" / "hall_2018" / "s014_glucotype_clinical.sqlite")
    df = pd.read_sql("SELECT * FROM clinical", con)
    con.close()
    df["subject"] = "hall_" + df["userID"]
    return df.set_index("subject")[CLINICAL].apply(pd.to_numeric, errors="coerce")


def embeddings(model, device) -> dict[str, pd.DataFrame]:
    return {c: eh.embed_subjects(model, eh.ROOT / eh.COHORTS[c]["shard"], device).set_index("subject")
            for c in COHORTS}


def cohens_d(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    a, b = X[y == 1], X[y == 0]
    pooled = np.sqrt(((len(a) - 1) * a.var(axis=0, ddof=1) + (len(b) - 1) * b.var(axis=0, ddof=1))
                     / (len(a) + len(b) - 2))
    return (a.mean(axis=0) - b.mean(axis=0)) / np.where(pooled > 0, pooled, np.nan)


def oof_scores(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold probe probabilities with the harness probe settings."""
    n_splits = 5
    if y.sum() < n_splits or (len(y) - y.sum()) < n_splits:
        n_splits = max(2, min(y.sum(), len(y) - y.sum()))
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        out[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return out


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def corr_row(v: np.ndarray, clin: pd.DataFrame) -> list[str]:
    out = []
    for c in CLINICAL:
        ok = clin[c].notna().values
        out.append(f"{spearmanr(v[ok], clin[c].values[ok])[0]:+.2f}")
    return out


def pc_probe(emb: dict, hall_ids: list, y: np.ndarray, seeds) -> tuple[dict, PCA, np.ndarray]:
    X_all = np.vstack([np.stack(emb[c]["embedding"].values) for c in COHORTS])
    pca = PCA(n_components=10).fit(X_all)
    X_hall = np.stack(emb["hall"].loc[hall_ids, "embedding"].values)
    pcs = pca.transform(X_hall)
    res = {name: [eh.probe_task(pcs[:, idx], y, seed=s)[0] for s in seeds] for name, idx in PC_SETS.items()}
    res["raw 128-D"] = [eh.probe_task(X_hall, y, seed=s)[0] for s in seeds]
    return res, pca, pcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a3", default="models/checkpoints/a3_masktoken_s42/best.pt")
    ap.add_argument("--t2d", default="models/checkpoints/a3_t2d_s42/best.pt")
    ap.add_argument("--pairs", type=int, nargs="*", default=[42, 0, 1, 2, 3, 4, 5],
                    help="training seeds of a3_masktoken_s<k> / a3_t2d_s<k> pairs for the PC check")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    ap.add_argument("--out", default="research/notes/hall_obesity_mechanism_raw.md")
    args = ap.parse_args()

    S4 = [f"data/processed/{s}.npz" for s in ("big_ideas_lab", "colas_2019", "azt1d", "manchester")]
    eh.check_no_pretrain_overlap(S4 + ["data/processed/shanghai_t2dm_pretrain.npz"], ["cgmacros", "hall"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    labels = eh.load_hall_labels().set_index("subject")
    clin_all = hall_clinical()
    sections = []

    emb = {name: embeddings(load_model(p, device), device) for name, p in (("A3", args.a3), ("T2D", args.t2d))}
    hall_ids = [s for s in emb["A3"]["hall"].index if s in labels.index and labels.loc[s, "obesity"] == labels.loc[s, "obesity"]]
    y = labels.loc[hall_ids, "obesity"].astype(int).values
    clin = clin_all.loc[hall_ids]
    sections.append(f"Hall subjects: {len(y)}, obesity positives {int(y.sum())}.\n")

    # (a) per-model dimensions
    for name in ("A3", "T2D"):
        X = np.stack(emb[name]["hall"].loc[hall_ids, "embedding"].values)
        d = cohens_d(X, y)
        top = np.argsort(-np.abs(np.nan_to_num(d)))[:TOP]
        rows = [[f"dim {j}", f"{d[j]:+.2f}"] + corr_row(X[:, j], clin) for j in top]
        sections.append(f"### (a) {name}: top {TOP} dimensions by |Cohen's d| (obese vs not), Spearman ρ with clinical features\n\n"
                        + table(["Dim", "d"] + CLINICAL, rows))

    # (b) Procrustes-aligned shift
    A = np.vstack([np.stack(emb["A3"][c]["embedding"].values) for c in COHORTS])
    B = np.vstack([np.stack(emb["T2D"][c].loc[emb["A3"][c].index, "embedding"].values) for c in COHORTS])
    Am, Bm = A.mean(0), B.mean(0)
    Rm, _ = orthogonal_procrustes(B - Bm, A - Am)
    B_al = (B - Bm) @ Rm + Am
    r2 = 1 - ((A - B_al) ** 2).sum() / ((A - Am) ** 2).sum()
    XA = np.stack(emb["A3"]["hall"].loc[hall_ids, "embedding"].values)
    XB = (np.stack(emb["T2D"]["hall"].loc[hall_ids, "embedding"].values) - Bm) @ Rm + Am
    dA, dB = cohens_d(XA, y), cohens_d(XB, y)
    shift = np.nan_to_num(dB - dA)
    top = np.argsort(-np.abs(shift))[:TOP]
    rows = [[f"dim {j}", f"{dA[j]:+.2f}", f"{dB[j]:+.2f}", f"{shift[j]:+.2f}"] + corr_row(XA[:, j], clin) for j in top]
    sections.append(f"### (b) Procrustes-aligned shift (T2D mapped onto A3; alignment R² = {r2:.3f} over {len(A)} eval subjects)\n\n"
                    + table(["Dim (A3 space)", "d A3", "d T2D aligned", "Δd"] + [f"ρ {c} (A3)" for c in CLINICAL], rows))

    # (c) seed-42 pair: PC probes, PC identity, probe-score correlations
    rows, id_rows, sc_rows = [], [], []
    for name in ("A3", "T2D"):
        res, pca, pcs = pc_probe(emb[name], hall_ids, y, args.seeds)
        rows.append([name] + [f"{np.mean(v):.3f} ± {np.std(v):.3f}" for v in res.values()])
        for i in range(3):
            r2s = []
            for c in ("mean_glucose", "BMI", "Weight"):
                ok = clin[c].notna().values
                r2s.append(f"{np.corrcoef(pcs[ok, i], clin[c].values[ok])[0, 1] ** 2:.2f}")
            id_rows.append([name, f"PC{i + 1}", f"{pca.explained_variance_ratio_[i]:.3f}"] + r2s)
        X = np.stack(emb[name]["hall"].loc[hall_ids, "embedding"].values)
        s = np.mean([oof_scores(X, y, seed) for seed in args.seeds], axis=0)
        sc_rows.append([name] + corr_row(s, clin))
    sections.append("### (c) Seed-42 pair: Hall obesity PR AUC by input (harness probe, probe seeds)\n\n"
                    + table(["Model"] + list(PC_SETS) + ["raw 128-D"], rows)
                    + "\n\nPC identity within Hall (PCA fit on all eval subjects); R² with clinical features:\n\n"
                    + table(["Model", "PC", "Variance share", "R² mean glucose", "R² BMI", "R² weight"], id_rows)
                    + "\n\nSpearman ρ of the out-of-fold raw-embedding probe score (mean over probe seeds) with clinical features:\n\n"
                    + table(["Model"] + CLINICAL, sc_rows))

    # (c) across pairs
    pair_rows, deltas = [], {k: [] for k in list(PC_SETS) + ["raw 128-D"]}
    for k in args.pairs:
        per = {}
        for name, p in (("A3", f"models/checkpoints/a3_masktoken_s{k}/best.pt"), ("T2D", f"models/checkpoints/a3_t2d_s{k}/best.pt")):
            e = embeddings(load_model(p, device), device)
            per[name], _, _ = pc_probe(e, hall_ids, y, args.seeds)
        row = [str(k)]
        for key in deltas:
            dlt = np.mean(per["T2D"][key]) - np.mean(per["A3"][key])
            deltas[key].append(dlt)
            row.append(f"{dlt:+.3f}")
        pair_rows.append(row)
        print("pair", k, row)
    pair_rows.append(["**mean**"] + [f"**{np.mean(v):+.3f}** ({sum(x > 0 for x in v)}/{len(v)})" for v in deltas.values()])
    sections.append("### (c) All pairs: Δ Hall obesity PR AUC (T2D − A3) by input\n\n"
                    + table(["Seed"] + list(deltas), pair_rows))

    out = eh.ROOT / args.out
    out.write_text("# Hall obesity mechanism: raw output of scripts/diag_hall_obesity.py\n\n"
                   f"- A3: `{args.a3}`; T2D: `{args.t2d}`; pairs for the PC check: {args.pairs}; probe seeds {args.seeds}\n\n"
                   + "\n\n".join(sections) + "\n")
    print(f"written {out}")


if __name__ == "__main__":
    main()
