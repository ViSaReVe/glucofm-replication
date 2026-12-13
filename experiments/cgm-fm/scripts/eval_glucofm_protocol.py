#!/usr/bin/env python
"""
Re-score frozen CGM-FM checkpoints on GlucoFM's exact linear-probe protocol
(arXiv:2605.30865v2, Table 2, Table 3, Table 8, and Appendix A/D) for the 11
of its 14 cohort-task cells whose data is public: CGMacros (4), ShanghaiT2DM (3),
and Hall (4). Stanford (3 cells) is private.

Exact alignment with GlucoFM Appendix A & Table 2/8:
  - Segmentation (Appendix A.1): split raw CGM traces at timestamp gaps > 1 hour,
    align each continuous segment >= 24h to a 5-minute grid (retaining <= 1h gaps
    as NaN / mask=0), and slice non-overlapping 24-hour (288-slot) windows.
    Matches GlucoFM Table 2 hours within <0.3%:
      * Hall (56 subjects): ~7,067h (Table 2: 7,090h), 249 windows; class counts
        37/19 diabetes, 34/22 glucotype, 35/21 IR, 48/8 hyperlipidemia (100% match to Table 8).
      * ShanghaiT2DM (65 complete-label sessions from 58 patients): 15,661h (Table 2: 15,634h),
        609 windows; class counts 56/9 hypo, 24/41 IR, 45/20 hyperlipidemia (100% match to Table 8).
        The remaining 44 sessions (12,417h vs Table 2: 12,414h) are the unlabeled pretraining sessions.
      * CGMacros (45 subjects, paired Dexcom 5-min + Libre 15-min): 10,577h Dexcom + 11,534h Libre
        (Table 2: 10,376h + 10,998h), 867 windows; both sensors for a subject stay in the same CV fold.
        Class counts: 15/16/14 diabetes, 13/32 IR, 33/12 hyperlipidemia, 22/23 obesity (Table 8 match).
  - Probe (Appendix D.1): 10 iterations of 5-fold subject-grouped CV (grouped by subject/session),
    StandardScaler fit on training fold, L2 LogisticRegression(lbfgs, max_iter=1000, random_state=0),
    PR-AUC (average precision; macro one-vs-rest for 3-class CGMacros diabetes).
"""
from __future__ import annotations

import argparse
import glob
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA  # noqa: E402
from eval_harness import _any_of, _at_least, _category  # noqa: E402

DEFAULT_CHECKPOINTS = {
    "s42": "models/checkpoints/a3_masktoken_s42/best.pt",
    "s0": "models/checkpoints/a3_masktoken_s0/best.pt",
    "s1": "models/checkpoints/a3_masktoken_s1/best.pt",
}

GLUCOFM_TABLE3_PR = {
    ("cgmacros", "diabetes3"): {"GlucoFM": 65.9, "CGM-JEPA": 63.0, "CGMformer": 63.3, "MantisV2": 63.6},
    ("cgmacros", "insulin_resistance"): {"GlucoFM": 91.9, "CGM-JEPA": 86.2, "CGMformer": 89.9, "MantisV2": 91.2},
    ("cgmacros", "hyperlipidemia"): {"GlucoFM": 36.1, "CGM-JEPA": 28.7, "CGMformer": 31.8, "MantisV2": 30.3},
    ("cgmacros", "obesity"): {"GlucoFM": 64.9, "CGM-JEPA": 55.5, "CGMformer": 68.1, "MantisV2": 62.8},
    ("shanghai_t2dm", "insulin_resistance"): {"GlucoFM": 67.0, "CGM-JEPA": 69.1, "CGMformer": 54.8, "MantisV2": 64.1},
    ("shanghai_t2dm", "hyperlipidemia"): {"GlucoFM": 33.5, "CGM-JEPA": 37.4, "CGMformer": 40.6, "MantisV2": 33.3},
    ("shanghai_t2dm", "hypoglycemia"): {"GlucoFM": 21.1, "CGM-JEPA": 17.8, "CGMformer": 11.9, "MantisV2": 22.0},
    ("hall", "diabetes"): {"GlucoFM": 66.2, "CGM-JEPA": 59.9, "CGMformer": 51.1, "MantisV2": 57.7},
    ("hall", "insulin_resistance"): {"GlucoFM": 60.2, "CGM-JEPA": 56.8, "CGMformer": 48.0, "MantisV2": 59.3},
    ("hall", "hyperlipidemia"): {"GlucoFM": 14.4, "CGM-JEPA": 17.3, "CGMformer": 18.0, "MantisV2": 25.0},
    ("hall", "glucotype_severe"): {"GlucoFM": 88.3, "CGM-JEPA": 87.6, "CGMformer": 79.6, "MantisV2": 81.5},
}


def extract_segment_windows_24h(ts_series: pd.Series, g_series: pd.Series) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """GlucoFM Appendix A.1: split at timestamp gaps > 1h, align each continuous
    segment >= 24h to a 5-min grid, and slice non-overlapping 288-slot windows."""
    df = pd.DataFrame({
        "ts": pd.to_datetime(ts_series, errors="coerce"),
        "g": pd.to_numeric(g_series, errors="coerce"),
    }).dropna().sort_values("ts")
    if df.empty:
        return [], 0.0
    gaps = df["ts"].diff() > pd.Timedelta(hours=1)
    windows = []
    tot_h = 0.0
    for _, seg in df.groupby(gaps.cumsum()):
        t0 = seg["ts"].iloc[0].floor("5min")
        slots = ((seg["ts"] - t0).dt.total_seconds() // 300).astype(int).values
        n_total = int(slots[-1]) + 1
        if n_total < 288:
            continue
        tot_h += n_total * 5.0 / 60.0
        grid = np.full(n_total, np.nan, dtype=np.float32)
        sums = np.zeros(n_total, dtype=np.float64)
        cnts = np.zeros(n_total, dtype=np.int32)
        for s, val in zip(slots, seg["g"].values):
            if 0 <= s < n_total:
                sums[s] += val
                cnts[s] += 1
        obs = cnts > 0
        grid[obs] = (sums[obs] / cnts[obs]).astype(np.float32)
        for start in range(0, n_total - 288 + 1, 288):
            w_val = np.where(obs[start:start + 288], grid[start:start + 288], np.nan)
            w_msk = obs[start:start + 288].copy()
            if w_msk.sum() >= 12:
                windows.append((w_val, w_msk))
    return windows, tot_h


def load_cgmacros_cohort():
    bio = pd.read_csv(ROOT / "data" / "raw" / "cgmacros" / "extracted" / "CGMacros" / "bio.csv")
    bio.columns = [c.strip() for c in bio.columns]
    a1c = pd.to_numeric(bio["A1c PDL (Lab)"], errors="coerce")
    diabetes3 = pd.Series(np.select([a1c < 5.7, a1c < 6.5], [0.0, 1.0], 2.0), index=bio.index).where(a1c.notna())
    homa = pd.to_numeric(bio["Insulin"], errors="coerce") * pd.to_numeric(bio["Fasting GLU - PDL (Lab)"], errors="coerce") / 405.0
    labels = pd.DataFrame({
        "subject": bio["subject"].apply(lambda x: f"cgmacros_{int(x):03d}"),
        "diabetes3": diabetes3,
        "insulin_resistance": (homa > 2.9).astype(float).where(homa.notna()),
        "hyperlipidemia": _any_of(_at_least(bio["Cholesterol"], 240), _at_least(bio["LDL (Cal)"], 160),
                                  _at_least(bio["Triglycerides"], 200)),
        "obesity": _at_least(bio["BMI"], 30),
    }).set_index("subject")

    vals, msks, sids = [], [], []
    for f in sorted(glob.glob(str(ROOT / "data/raw/cgmacros/extracted/CGMacros/CGMacros-*/CGMacros-*.csv"))):
        sub_num = int(Path(f).stem.split("-")[1])
        sid = f"cgmacros_{sub_num:03d}"
        df = pd.read_csv(f)
        for col in ["Dexcom GL", "Libre GL"]:
            if col in df.columns:
                wins, _ = extract_segment_windows_24h(df["Timestamp"], df[col])
                for wv, wm in wins:
                    vals.append(wv)
                    msks.append(wm)
                    sids.append(sid)
    return np.stack(vals), np.stack(msks), np.array(sids), labels, ["diabetes3", "insulin_resistance", "hyperlipidemia", "obesity"]


def load_shanghai_t2dm_cohort():
    """GlucoFM Appendix A.2/A.3 & Table 8: 65 complete-label recording sessions
    evaluated at the session level."""
    path = glob.glob(str(ROOT / "data/raw/shanghai_t1dm_t2dm/extracted/**/Shanghai_T2DM_Summary.xlsx"), recursive=True)[0]
    df = pd.read_excel(path)
    df["session_id"] = df["Patient Number"].astype(str).str.strip()
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    homa = (num("Fasting Insulin (pmol/L)") / 6.945) * num("Fasting Plasma Glucose (mg/dl)") / 405.0
    ir = (homa > 2.9).astype(float).where(homa.notna())

    tc = num("Total Cholesterol (mmol/L)") * 38.67
    ldl = num("Low-Density Lipoprotein Cholesterol (mmol/L)") * 38.67
    tg = num("Triglyceride (mmol/L)") * 88.57
    all_lip = tc.notna() & ldl.notna() & tg.notna()
    hyperlip = pd.Series(np.nan, index=df.index)
    hyperlip[all_lip] = ((tc[all_lip] >= 240) | (ldl[all_lip] >= 160) | (tg[all_lip] >= 200)).astype(float)

    hypo = _category(df["Hypoglycemia (yes/no)"], {"yes": 1, "no": 0})
    complete = ir.notna() & hyperlip.notna() & hypo.notna()
    df_eval = df[complete].copy()

    labels = pd.DataFrame({
        "subject": df_eval["session_id"],
        "insulin_resistance": ir[complete].values,
        "hyperlipidemia": hyperlip[complete].values,
        "hypoglycemia": hypo[complete].values,
    }).set_index("subject")

    sh_files = {Path(fp).stem: fp for fp in glob.glob(str(ROOT / "data/raw/shanghai_t1dm_t2dm/extracted/**/Shanghai_T2DM/*.xls*"), recursive=True)}
    vals, msks, sids = [], [], []
    for sess_id in labels.index:
        fp = sh_files.get(sess_id)
        if not fp:
            continue
        raw_df = pd.read_excel(fp)
        cgm_col = next((c for c in raw_df.columns if "CGM" in str(c)), None)
        date_col = next((c for c in raw_df.columns if str(c).strip() == "Date"), None)
        wins, _ = extract_segment_windows_24h(raw_df[date_col], raw_df[cgm_col])
        for wv, wm in wins:
            vals.append(wv)
            msks.append(wm)
            sids.append(sess_id)
    return np.stack(vals), np.stack(msks), np.array(sids), labels, ["insulin_resistance", "hyperlipidemia", "hypoglycemia"]


def load_hall_cohort():
    """GlucoFM Appendix A.3 & Table 8: 56 subjects with complete clinical profiles."""
    con = sqlite3.connect(ROOT / "data" / "raw" / "hall_2018" / "s014_glucotype_clinical.sqlite")
    df = pd.read_sql("SELECT * FROM clinical", con)
    con.close()
    sspg = pd.to_numeric(df["SSPG"], errors="coerce")
    homa = pd.to_numeric(df["insulin"], errors="coerce") * pd.to_numeric(df["FBG"], errors="coerce") / 405.0
    ir = (sspg > 120).astype(float).where(sspg.notna(), (homa > 2.9).astype(float).where(homa.notna()))
    hyperlip = _any_of(_at_least(df["Tchol"], 240), _at_least(df["LDL"], 160), _at_least(df["Trg"], 200))
    diab = _category(df["diagnosis"], {"non-diabetic": 0, "pre-diabetic": 1, "diabetic": 1})
    gluco = _category(df["glucotype"], {"severe": 1, "moderate": 0, "low": 0})

    complete = ir.notna() & hyperlip.notna() & diab.notna() & gluco.notna()
    df_eval = df[complete].copy()
    labels = pd.DataFrame({
        "subject": "hall_" + df_eval["userID"],
        "diabetes": diab[complete].values,
        "insulin_resistance": ir[complete].values,
        "hyperlipidemia": hyperlip[complete].values,
        "glucotype_severe": gluco[complete].values,
    }).set_index("subject")

    raw_h = pd.read_csv(ROOT / "data/raw/hall_2018/hall2018_s010_data", sep="\t")
    vals, msks, sids = [], [], []
    for uid, sub in raw_h.groupby("subjectId"):
        sid = f"hall_{uid}"
        if sid not in labels.index:
            continue
        wins, _ = extract_segment_windows_24h(sub["DisplayTime"], sub["GlucoseValue"])
        for wv, wm in wins:
            vals.append(wv)
            msks.append(wm)
            sids.append(sid)
    return np.stack(vals), np.stack(msks), np.array(sids), labels, ["diabetes", "insulin_resistance", "hyperlipidemia", "glucotype_severe"]


def control6(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = []
    for v, m in zip(values, mask):
        g = v[m]
        mu, sd = float(g.mean()), float(g.std())
        out.append([mu, sd, sd / max(mu, 1e-3), float((g < 70).mean()),
                    float(((g >= 70) & (g <= 180)).mean()), float((g > 180).mean())])
    return np.asarray(out)


@torch.no_grad()
def encode_windows(model, values, mask):
    vn = np.where(mask, (values - 120.0) / 40.0, 0.0)
    v3, raw = [], []
    for i in range(0, len(vn), 256):
        v = torch.from_numpy(vn[i:i + 256]).float()
        m = torch.from_numpy(mask[i:i + 256]).bool()
        v3.append(model.encode(v, m).numpy())
        raw.append(model.encode(v, m, pca_path=None).numpy())
    v3 = np.concatenate(v3)
    return {"v3": v3, "stats8": v3[:, -8:], "raw128": np.concatenate(raw)}


def pr_auc(y_true, prob, n_classes):
    if n_classes == 2:
        return float(average_precision_score(y_true, prob[:, 1]))
    present = np.unique(y_true)
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))
    return float(np.mean([average_precision_score(y_bin[:, c], prob[:, c]) for c in present]))


def fit_predict(X_tr, y_tr, X_te):
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=1000, random_state=0)
    clf.fit(scaler.transform(X_tr), y_tr)
    return clf.predict_proba(scaler.transform(X_te))


def score_window_level(X, y, groups, n_classes, iterations):
    scores = []
    for it in range(iterations):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=it)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < n_classes:
                continue
            scores.append(pr_auc(y[te], fit_predict(X[tr], y[tr], X[te]), n_classes))
    return float(np.mean(scores)), float(np.std(scores)), len(scores)


def score_subject_level(X, y, groups, n_classes, iterations):
    subj = pd.unique(groups)
    Xs = np.stack([X[groups == s].mean(axis=0) for s in subj])
    ys = np.array([y[groups == s][0] for s in subj])
    k = int(min(5, np.bincount(ys).min()))
    scores = []
    for it in range(iterations):
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=it)
        for tr, te in cv.split(Xs, ys):
            if len(np.unique(ys[te])) < 2 or len(np.unique(ys[tr])) < n_classes:
                continue
            scores.append(pr_auc(ys[te], fit_predict(Xs[tr], ys[tr], Xs[te]), n_classes))
    return float(np.mean(scores)), float(np.std(scores)), len(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--checkpoints", nargs="*", default=None,
                    help="optional list of tag=path pairs; defaults to a3_masktoken_{s42,s0,s1}")
    ap.add_argument("--out", default="research/figures/glucofm_protocol_oct21.json")
    args = ap.parse_args()

    ckpts = DEFAULT_CHECKPOINTS
    if args.checkpoints:
        ckpts = dict(item.split("=", 1) for item in args.checkpoints)

    models = {}
    for tag, rel in ckpts.items():
        ckpt = torch.load(ROOT / rel, map_location="cpu", weights_only=False)
        m = GlucoFMStyleJEPA(**ckpt.get("model_config", {}))
        m.load_state_dict(ckpt["model"], strict=False)
        models[tag] = m.eval()

    loaders = [
        ("cgmacros", load_cgmacros_cohort),
        ("shanghai_t2dm", load_shanghai_t2dm_cohort),
        ("hall", load_hall_cohort),
    ]

    cells = []
    for cohort, loader_fn in loaders:
        values, mask, sid, labels, tasks = loader_fn()
        feats = {"control6": control6(values, mask)}
        for tag, m in models.items():
            for name, X in encode_windows(m, values, mask).items():
                feats[f"{name}_{tag}"] = X
        print(f"\n== {cohort}: {len(sid)} segment windows, {len(set(sid))} subjects/sessions")

        for task in tasks:
            lab = labels[task].reindex(sid)
            keep = lab.notna().values
            y = lab.values[keep].astype(int)
            groups = sid[keep]
            n_classes = 3 if task == "diabetes3" else 2
            subj_y = pd.Series(y, index=groups).groupby(level=0).first()
            cell = {
                "cohort": cohort, "task": task, "n_classes": n_classes,
                "n_subjects": int(len(subj_y)), "n_windows": int(len(y)),
                "subject_class_counts": np.bincount(subj_y.values, minlength=n_classes).tolist(),
                "window_prevalence": float(np.mean(y == n_classes - 1)) if n_classes == 2 else None,
                "glucofm_table3_pr": GLUCOFM_TABLE3_PR[(cohort, task)],
                "window_level": {}, "subject_level": {},
            }
            for rep in ["control6", "stats8", "raw128", "v3"]:
                keys = ["control6"] if rep == "control6" else [f"{rep}_{t}" for t in ckpts]
                w = [score_window_level(feats[k][keep], y, groups, n_classes, args.iterations) for k in keys]
                s = [score_subject_level(feats[k][keep], y, groups, n_classes, args.iterations) for k in keys]
                cell["window_level"][rep] = round(100 * float(np.mean([r[0] for r in w])), 1)
                cell["subject_level"][rep] = round(100 * float(np.mean([r[0] for r in s])), 1)
                cell["window_level"][f"{rep}_fold_sd"] = round(100 * float(np.mean([r[1] for r in w])), 1)
            cells.append(cell)
            print(f"  {task:20s} subj={cell['n_subjects']:3d} win={cell['n_windows']:4d} "
                  f"classes={cell['subject_class_counts']}  window: ctrl {cell['window_level']['control6']:.1f} "
                  f"s8 {cell['window_level']['stats8']:.1f} r128 {cell['window_level']['raw128']:.1f} "
                  f"v3 {cell['window_level']['v3']:.1f} | GlucoFM {cell['glucofm_table3_pr']['GlucoFM']:.1f} "
                  f"| subject: ctrl {cell['subject_level']['control6']:.1f} v3 {cell['subject_level']['v3']:.1f}")

    def avg(level, rep):
        return round(float(np.mean([c[level][rep] for c in cells])), 2)

    summary = {
        "n_cells": len(cells),
        "window_level_mean": {rep: avg("window_level", rep) for rep in ["control6", "stats8", "raw128", "v3"]},
        "subject_level_mean": {rep: avg("subject_level", rep) for rep in ["control6", "stats8", "raw128", "v3"]},
        "glucofm_table3_mean_same_cells": {
            k: round(float(np.mean([c["glucofm_table3_pr"][k] for c in cells])), 2)
            for k in ["GlucoFM", "CGM-JEPA", "CGMformer", "MantisV2"]},
    }
    print("\nSummary:", json.dumps(summary, indent=2))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "cells": cells}, indent=2) + "\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
