#!/usr/bin/env python
"""
Per-subject clearance rate (pooled Deconv-SysID) appended to the frozen
A3-TopK v3 12-D readout as a 13th feature. Readout-only; does NOT modify
src/cgmfm/model.py and trains nothing.

Instead of a per-day k_disp (median of a handful of points, ICC 0.06-0.31 in
research/notes/deconv_fractal_test.md), pool every autonomous-decay point from
ALL of a subject's days and estimate one clearance rate per subject:
  points: smoothed g > 70 mg/dL, dg/dt < 0, d2g/dt2 >= 0
  log(g) = -k t + c  =>  pointwise k = -(dg/dt)/g  (1/h)
  k_subj_med   = median of pooled -(dg/dt)/g                 (primary, pre-declared)
  k_subj_huber = Huber fit of -(dg/dt) = k * g, no intercept  (robust regression form)
  k_subj_basal = median of -(dg/dt)/(g - basal) over g - basal > 10,
                 basal = subject's 10th percentile over all days (sensitivity)
Subjects with < MIN_POINTS pooled points fall back to the pretrain prior
(median over pretrain subjects; pretrain shards only).
Smoothing, derivatives and 15-min-cadence gap bridging are reused verbatim
from scripts/diag_deconv_fractal.py.

Protocol = scripts/diag_deconv_fractal.py: a3_masktoken_{s42,s0,s1} frozen,
v3 12-D = subject mean of model.encode(), cohorts cgmacros/shanghai_split/hall
(12 tasks), harness probe_task over probe seeds 0-9, 3 pure-noise controls.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import HuberRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cgmfm.model import GlucoFMStyleJEPA  # noqa: E402
import eval_harness as H  # noqa: E402
from diag_deconv_fractal import (CKPTS, COHORTS, PRETRAIN_SHARDS, SEEDS,  # noqa: E402
                                 bridge_short_gaps, day_operators, masked_smooth)

FEATS = ["k_subj_med", "k_subj_huber", "k_subj_basal"]
MIN_POINTS = 6
FUNC_NAMES = ["mean", "std", "pct_lt70", "pct_gt180", "max_dg_dt", "noc_mean", "acf_30m", "acf_int_3h"]


def day_decay_points(v: np.ndarray, m: np.ndarray):
    """(g, -dg/dt) at convex decaying points of one day, g > 70 (mg/dL, mg/dL/min)."""
    m = m.astype(bool)
    if m.sum() < 36:
        return np.empty(0), np.empty(0)
    v, m = bridge_short_gaps(v, m)
    s, vs = masked_smooth(v, m)
    ok = vs[:-2] & vs[1:-1] & vs[2:]
    dg = (s[2:] - s[:-2]) / 10.0
    d2g = (s[2:] - 2 * s[1:-1] + s[:-2]) / 25.0
    g = s[1:-1]
    sel = ok & (g > 70.0) & (dg < 0) & (d2g >= 0)
    return g[sel], -dg[sel]


def subject_clearance(days: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    gs, rs, obs = [], [], []
    for v, m in days:
        g, r = day_decay_points(v, m)
        gs.append(g); rs.append(r); obs.append(v[m.astype(bool)])
    g, r = np.concatenate(gs), np.concatenate(rs)
    out = {"n_points": int(len(g)), "n_days": len(days)}
    if len(g) < MIN_POINTS:
        return {**out, **{k: np.nan for k in FEATS}}
    out["k_subj_med"] = float(np.median(r / g)) * 60.0
    try:
        hub = HuberRegressor(fit_intercept=False, max_iter=500).fit(g[:, None], r)
        out["k_subj_huber"] = float(hub.coef_[0]) * 60.0
    except ValueError:
        out["k_subj_huber"] = float(np.sum(g * r) / np.sum(g * g)) * 60.0
    basal = float(np.percentile(np.concatenate(obs), 10))
    gb = g - basal
    keep = gb > 10.0
    out["k_subj_basal"] = float(np.median(r[keep] / gb[keep])) * 60.0 if keep.sum() >= MIN_POINTS else np.nan
    return out


def shard_subject_clearance(shard: str, keep_ids: set[str] | None = None,
                            day_filter=None) -> pd.DataFrame:
    arr = np.load(ROOT / shard, allow_pickle=True)
    sid = arr["subject_id"].astype(str)
    rows = []
    for u in pd.unique(sid):
        if keep_ids is not None and u not in keep_ids:
            continue
        idx = np.where(sid == u)[0]
        if day_filter is not None:
            idx = day_filter(idx)
        if len(idx) == 0:
            continue
        days = [(np.asarray(arr["values"][i], float), np.asarray(arr["mask"][i], bool)) for i in idx]
        rows.append({"subject": u, **subject_clearance(days)})
    return pd.DataFrame(rows)


def per_day_kdisp_mean(shard: str, keep_ids: set[str], day_filter) -> pd.Series:
    """Old method for the reliability comparison: mean of defined daily k_disp."""
    arr = np.load(ROOT / shard, allow_pickle=True)
    sid = arr["subject_id"].astype(str)
    out = {}
    for u in keep_ids:
        idx = day_filter(np.where(sid == u)[0])
        vals = [day_operators(np.asarray(arr["values"][i], float), np.asarray(arr["mask"][i], bool))["k_disp"]
                for i in idx]
        vals = [x for x in vals if np.isfinite(x)]
        out[u] = np.mean(vals) if vals else np.nan
    return pd.Series(out)


def split_half(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    """Spearman-Brown corrected odd/even-day split-half reliability (Pearson)."""
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 5:
        return np.nan, len(d)
    r = np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1]
    return float(2 * r / (1 + r)), len(d)


def continuous_ir(cohort: str) -> pd.DataFrame | None:
    if cohort == "hall":
        import sqlite3
        con = sqlite3.connect(ROOT / "data" / "raw" / "hall_2018" / "s014_glucotype_clinical.sqlite")
        df = pd.read_sql("SELECT * FROM clinical", con)
        con.close()
        return pd.DataFrame({"subject": "hall_" + df["userID"], "ir_cont": pd.to_numeric(df["SSPG"], errors="coerce")})
    if cohort == "cgmacros":
        bio = pd.read_csv(ROOT / "data" / "raw" / "cgmacros" / "extracted" / "CGMacros" / "bio.csv")
        bio.columns = [c.strip() for c in bio.columns]
        fpg = pd.to_numeric(bio["Fasting GLU - PDL (Lab)"], errors="coerce")
        ins = pd.to_numeric(bio["Insulin"], errors="coerce")
        return pd.DataFrame({"subject": bio["subject"].apply(lambda x: f"cgmacros_{int(x):03d}"),
                             "ir_cont": fpg * ins / 405.0})  # HOMA-IR
    return None


def run(args):
    device = torch.device(args.device)
    out_dir = ROOT / "models" / "eval" / "per_subject_clearance"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("pretrain prior ...", flush=True)
    pre = pd.concat([shard_subject_clearance(s) for s in PRETRAIN_SHARDS], ignore_index=True)
    mu = pre[FEATS].median()
    print(mu.to_string(), f"\npretrain subjects {len(pre)}, undefined {pre[FEATS].isna().sum().to_dict()}", flush=True)

    # subject clearance per eval cohort (eval subjects only)
    clear, reliab, cont = {}, {}, {}
    for c in COHORTS:
        cfg = H.COHORTS[c]
        lab = cfg["labels"]()
        ids = H.cohort_eval_ids(cfg)
        sids = set(np.load(ROOT / cfg["shard"], allow_pickle=True)["subject_id"].astype(str))
        ids = (ids if ids is not None else sids) & sids
        df = shard_subject_clearance(cfg["shard"], ids)
        df["fallback"] = df["k_subj_med"].isna()
        for k in FEATS:
            df[k] = df[k].fillna(mu[k])
        clear[c] = df
        odd, even = (lambda i: i[0::2]), (lambda i: i[1::2])
        multi = {u for u, n in zip(df["subject"], df["n_days"]) if n >= 2}
        po = shard_subject_clearance(cfg["shard"], multi, odd).set_index("subject")["k_subj_med"]
        pe = shard_subject_clearance(cfg["shard"], multi, even).set_index("subject")["k_subj_med"]
        do = per_day_kdisp_mean(cfg["shard"], multi, odd)
        de = per_day_kdisp_mean(cfg["shard"], multi, even)
        reliab[c] = {"pooled_k_subj_med": split_half(po, pe), "per_day_k_disp_mean": split_half(do, de),
                     "median_points": float(df["n_points"].median()), "median_days": float(df["n_days"].median()),
                     "n_fallback": int(df["fallback"].sum()), "n_subjects": len(df)}
        cont[c] = continuous_ir(c)
        print(c, reliab[c], flush=True)

    rows, frames_s42 = [], None
    variants = {"v3": [], **{f"+{k}": [k] for k in FEATS}, **{f"+noise{i}": [f"__noise{i}"] for i in range(3)}}
    for ck_i, (ck, path) in enumerate(CKPTS.items()):
        ckpt = torch.load(ROOT / path, map_location=device, weights_only=False)
        model = GlucoFMStyleJEPA(**ckpt.get("model_config", {})).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        frames = {}
        for c in COHORTS:
            cfg = H.COHORTS[c]
            shard = ROOT / cfg["shard"]
            df = H.align_cohort_frames(H.embed_subjects(model, shard, device), H.handcrafted_features(shard),
                                       cfg["labels"](), c)
            ids = H.cohort_eval_ids(cfg)
            if ids is not None:
                df = df[df["subject"].isin(ids)].reset_index(drop=True)
            df = df.merge(clear[c], on="subject", how="left", validate="one_to_one")
            assert df["k_subj_med"].notna().all(), c
            rng = np.random.default_rng(1000 + ck_i)  # same noise draws as diag_deconv_fractal.py
            for i in range(3):
                df[f"__noise{i}"] = rng.standard_normal(len(df))
            frames[c] = df
            X_v3 = np.stack(df["model_embedding"].values)
            assert X_v3.shape[1] == 12
            for vname, cols in variants.items():
                X = X_v3 if not cols else np.hstack([X_v3, df[cols].to_numpy(float)])
                for task in cfg["tasks"]:
                    keep = df[task].notna().values
                    y = df.loc[keep, task].astype(int).values
                    for seed in SEEDS:
                        ap_, _, _, _ = H.probe_task(X[keep], y, seed=seed)
                        rows.append({"ckpt": ck, "variant": vname, "cohort": c, "task": task, "seed": seed,
                                     "pr_auc": ap_, "n": int(len(y)), "n_pos": int(y.sum())})
            print(f"[{ck}] {c} done", flush=True)
        if ck == "s42":
            frames_s42 = frames
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "results_long.csv", index=False)

    # label association (point-biserial r, s42 frames, same as deconv diagnostics) + continuous IR
    assoc = {}
    for c, df in frames_s42.items():
        for task in H.COHORTS[c]["tasks"]:
            keep = df[task].notna()
            y = df.loc[keep, task].astype(float).values
            assoc[f"{c}/{task}"] = {k: float(np.corrcoef(df.loc[keep, k], y)[0, 1]) for k in FEATS}
        if cont[c] is not None:
            d = df.merge(cont[c], on="subject", how="left").dropna(subset=["ir_cont"])
            assoc[f"{c}/IR_continuous_spearman"] = {k: float(spearmanr(d[k], d["ir_cont"])[0]) for k in FEATS}
            assoc[f"{c}/IR_continuous_spearman"]["n"] = int(len(d))
    pooled = pd.concat(frames_s42.values(), ignore_index=True)
    E = np.stack(pooled["model_embedding"].values)
    A_ = np.hstack([E, np.ones((len(E), 1))])
    orth = {}
    for k in FEATS:
        x = pooled[k].to_numpy(float)
        beta, *_ = np.linalg.lstsq(A_, x, rcond=None)
        corr = {f: float(np.corrcoef(x, E[:, 4 + j])[0, 1]) for j, f in enumerate(FUNC_NAMES)}
        top = max(corr, key=lambda f: abs(corr[f]))
        orth[k] = {"r2_from_v3_12d": float(1 - np.sum((x - A_ @ beta) ** 2) / np.sum((x - x.mean()) ** 2)),
                   "max_r_with": top, "r": corr[top]}
    pd.concat(clear.values(), keys=clear.keys(), names=["cohort"]).to_csv(out_dir / "subject_clearance.csv")
    (out_dir / "diagnostics.json").write_text(json.dumps(
        {"prior_mu": mu.to_dict(), "reliability": reliab, "label_assoc": assoc, "orthogonality": orth}, indent=2))
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    run(ap.parse_args())
