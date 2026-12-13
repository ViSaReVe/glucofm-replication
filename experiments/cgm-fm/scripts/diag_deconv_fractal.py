#!/usr/bin/env python
"""
Step 1 readout test (research/notes/innovation_directions.md, Directions 1+2):
Deconv-SysID + Fractal-Flow closed-form operators appended to the frozen
A3-TopK v3 12-D readout. Standalone: does NOT modify src/cgmfm/model.py.

Protocol (identical to scripts/eval_harness.py):
  - checkpoints a3_masktoken_{s42,s0,s1} (frozen), v3 12-D = model.encode()
  - per-day features, subject = mean over all of the subject's days
  - cohorts cgmacros, shanghai_split, hall (12 tasks), probe seeds 0-9,
    harness probe_task (StandardScaler + balanced LogisticRegression, 5-fold)
New operators use the same coverage shrinkage as the v3 functionals:
  day value -> mu_pretrain + cov_d * (f_d - mu_pretrain), undefined day -> mu_pretrain,
  mu_pretrain = median over pretrain subjects of their mean daily value
  (pretrain shards only: big_ideas_lab, colas_2019, azt1d, manchester).

Exploratory (NOT in the 12-task mean): HOMA-B bottom-tertile "beta-cell proxy"
tasks for cgmacros and hall (the 12-task benchmark has no beta-cell label).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cgmfm.model import GlucoFMStyleJEPA  # noqa: E402
import eval_harness as H  # noqa: E402

PRETRAIN_SHARDS = ["data/processed/big_ideas_lab.npz", "data/processed/colas_2019.npz",
                   "data/processed/azt1d.npz", "data/processed/manchester.npz"]
CKPTS = {"s42": "models/checkpoints/a3_masktoken_s42/best.pt",
         "s0": "models/checkpoints/a3_masktoken_s0/best.pt",
         "s1": "models/checkpoints/a3_masktoken_s1/best.pt"}
COHORTS = ["cgmacros", "shanghai_split", "hall"]
SEEDS = list(range(10))

DECONV = ["k_disp", "kappa_brake", "tail_2h_1h", "noc_floor", "dawn_slope"]
FRACTAL = ["delta_H", "A_15m", "A_30m", "A_1h", "A_2h", "A_3h"]
EXTRA = ["H_fast", "H_slow"]
ALL_OPS = DECONV + FRACTAL + EXTRA

# ----------------------------------------------------------------------------
# Operators (per day, mg/dL on the 5-min grid; NaN = undefined for that day)
# ----------------------------------------------------------------------------
_GK = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2)
_GK /= _GK.sum()
LAGS = {"15m": 3, "30m": 6, "45m": 9, "1h": 12, "2h": 24, "3h": 36}


def masked_smooth(v: np.ndarray, m: np.ndarray):
    """Mask-aware Gaussian smoothing (sigma = 10 min). Point valid only if
    observed itself and >= 60% of the kernel weight is observed."""
    vf = np.where(m, v, 0.0)
    num = np.convolve(vf, _GK, mode="same")
    den = np.convolve(m.astype(float), _GK, mode="same")
    s = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    valid = m & (den >= 0.6)
    return s, valid


def bridge_short_gaps(v: np.ndarray, m: np.ndarray, max_gap: int = 2):
    """Linear bridge across <= max_gap missing slots (native 15-min cadence,
    e.g. Shanghai). Longer gaps (true sensor dropouts) stay missing."""
    vb, mb = v.copy(), m.copy()
    idx = np.where(m)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            t = np.arange(a + 1, b)
            vb[t] = v[a] + (v[b] - v[a]) * (t - a) / (b - a)
            mb[t] = True
    return vb, mb


def day_operators(v: np.ndarray, m: np.ndarray) -> dict:
    out = {k: np.nan for k in ALL_OPS}
    m = m.astype(bool)
    n_obs = int(m.sum())
    if n_obs < 36:
        return out
    obs = v[m]
    basal = float(np.percentile(obs, 10))
    v_raw, m_raw = v, m
    v, m = bridge_short_gaps(v_raw, m_raw)          # Deconv ops only

    # ---- Deconv-SysID ----------------------------------------------------
    s, vs = masked_smooth(v, m)
    ok = vs[:-2] & vs[1:-1] & vs[2:]                      # centre index t = 1..286
    dg = (s[2:] - s[:-2]) / 10.0                          # mg/dL/min
    d2g = (s[2:] - 2 * s[1:-1] + s[:-2]) / 25.0           # mg/dL/min^2
    g = s[1:-1] - basal
    dg = np.where(ok, dg, np.nan)
    d2g = np.where(ok, d2g, np.nan)

    clear = ok & (g > 10.0) & (dg < 0) & (d2g >= 0)       # autonomous post-peak decay
    if clear.sum() >= 6:
        out["k_disp"] = float(np.median(-dg[clear] / g[clear])) * 60.0   # 1/h

    rise = ok & (dg > 0.25)
    if rise.sum() >= 6:
        num = np.sum(np.maximum(-d2g[rise], 0.0) * dg[rise])
        den = np.sum(dg[rise] ** 2)
        out["kappa_brake"] = float(num / max(den, 1e-9)) * 60.0          # 1/h

    gs = s - basal
    ratios = []
    for t in np.where(vs & (gs >= 20.0))[0]:
        lo, hi = max(0, t - 18), min(len(s), t + 19)
        win = np.where(vs[lo:hi], s[lo:hi], -np.inf)
        if s[t] < win.max():
            continue
        t60, t120 = t + 12, t + 24
        if t120 < len(s) and vs[t60] and vs[t120]:
            ratios.append(np.clip(gs[t120] / max(gs[t60], 5.0), 0.0, 2.0))
    if ratios:
        out["tail_2h_1h"] = float(np.median(ratios))

    noc = m[12:60]                                         # 01:00-05:00
    if noc.sum() >= 24:
        out["noc_floor"] = float(v[12:60][noc].mean())

    dw = m[48:84]                                          # 04:00-07:00
    if dw.sum() >= 18:
        t_h = (np.arange(48, 84)[dw]) * 5.0 / 60.0
        out["dawn_slope"] = float(np.polyfit(t_h, v[48:84][dw], 1)[0])   # mg/dL/h

    # ---- Fractal-Flow (exact pairs, zero interpolation) --------------------
    V, A = {}, {}
    for name, lag in LAGS.items():
        pair = m_raw[lag:] & m_raw[:-lag]
        if pair.sum() < 30:
            continue
        d = (v_raw[lag:] - v_raw[:-lag])[pair]
        V[name] = float(np.mean(d ** 2)) + 1e-6
        A[name] = float(np.mean(d ** 3) / V[name] ** 1.5)
    if all(k in V for k in ("15m", "45m")):
        out["H_fast"] = 0.5 * np.log(V["45m"] / V["15m"]) / np.log(3.0)
    if all(k in V for k in ("1h", "3h")):
        out["H_slow"] = 0.5 * np.log(V["3h"] / V["1h"]) / np.log(3.0)
    if np.isfinite(out["H_fast"]) and np.isfinite(out["H_slow"]):
        out["delta_H"] = out["H_fast"] - out["H_slow"]
    for name in ("15m", "30m", "1h", "2h", "3h"):
        if name in A:
            out[f"A_{name}"] = A[name]
    return out


def shard_day_ops(shard: str) -> pd.DataFrame:
    arr = np.load(ROOT / shard, allow_pickle=True)
    rows = []
    for v, m, sid in zip(arr["values"], arr["mask"], arr["subject_id"]):
        ops = day_operators(np.asarray(v, float), np.asarray(m, bool))
        ops["subject"] = str(sid)
        ops["cov"] = float(np.asarray(m, bool).mean())
        rows.append(ops)
    return pd.DataFrame(rows)


def pretrain_prior() -> pd.Series:
    df = pd.concat([shard_day_ops(s) for s in PRETRAIN_SHARDS], ignore_index=True)
    subj = df.groupby("subject")[ALL_OPS].mean()          # nanmean over defined days
    return subj.median()


def subject_ops(day_df: pd.DataFrame, mu: pd.Series) -> pd.DataFrame:
    d = day_df.copy()
    for k in ALL_OPS:
        f = d[k].fillna(mu[k])
        d[k] = mu[k] + d["cov"] * (f - mu[k])
    return d.groupby("subject")[ALL_OPS].mean().reset_index()


def day_icc(day_df: pd.DataFrame) -> dict:
    """One-way ICC(1) on raw defined daily values (day-to-day reliability)."""
    out = {}
    for k in ALL_OPS:
        d = day_df[["subject", k]].dropna()
        g = d.groupby("subject")[k]
        n_i = g.size()
        d = d[d["subject"].isin(n_i[n_i >= 2].index)]
        if d["subject"].nunique() < 5:
            out[k] = np.nan
            continue
        g = d.groupby("subject")[k]
        n_i, means = g.size(), g.mean()
        grand = d[k].mean()
        a = len(n_i)
        N = len(d)
        msb = np.sum(n_i * (means - grand) ** 2) / (a - 1)
        msw = np.sum((d[k] - d["subject"].map(means)) ** 2) / (N - a)
        n0 = (N - np.sum(n_i ** 2) / N) / (a - 1)
        out[k] = float((msb - msw) / (msb + (n0 - 1) * msw))
    return out


# ----------------------------------------------------------------------------
# Exploratory beta-cell proxy labels (HOMA-B bottom tertile)
# ----------------------------------------------------------------------------
def homab_low(fpg_mgdl: pd.Series, insulin: pd.Series) -> pd.Series:
    fpg = pd.to_numeric(fpg_mgdl, errors="coerce") / 18.0
    ins = pd.to_numeric(insulin, errors="coerce")
    denom = fpg - 3.5
    homab = (20.0 * ins / denom).where(denom > 0.3)
    thr = homab.quantile(1 / 3)
    return (homab <= thr).astype(float).where(homab.notna())


def extra_labels(cohort: str) -> pd.DataFrame | None:
    if cohort == "hall":
        import sqlite3
        con = sqlite3.connect(ROOT / "data" / "raw" / "hall_2018" / "s014_glucotype_clinical.sqlite")
        df = pd.read_sql("SELECT * FROM clinical", con)
        con.close()
        return pd.DataFrame({"subject": "hall_" + df["userID"],
                             "betacell_homab_low": homab_low(df["FBG"], df["insulin"])})
    if cohort == "cgmacros":
        bio = pd.read_csv(ROOT / "data" / "raw" / "cgmacros" / "extracted" / "CGMacros" / "bio.csv")
        bio.columns = [c.strip() for c in bio.columns]
        return pd.DataFrame({"subject": bio["subject"].apply(lambda x: f"cgmacros_{int(x):03d}"),
                             "betacell_homab_low": homab_low(bio["Fasting GLU - PDL (Lab)"], bio["Insulin"])})
    return None


# ----------------------------------------------------------------------------
def build_cohort_frames(model, device, mu) -> dict:
    frames, iccs = {}, {}
    for name in COHORTS:
        cfg = H.COHORTS[name]
        shard = ROOT / cfg["shard"]
        emb_df = H.embed_subjects(model, shard, device)
        hc_df = H.handcrafted_features(shard)
        df = H.align_cohort_frames(emb_df, hc_df, cfg["labels"](), name)
        split_ids = H.cohort_eval_ids(cfg)
        if split_ids is not None:
            df = df[df["subject"].isin(split_ids)].reset_index(drop=True)
        day_df = shard_day_ops(cfg["shard"])
        df = df.merge(subject_ops(day_df, mu), on="subject", how="left", validate="one_to_one")
        ex = extra_labels(name)
        if ex is not None:
            df = df.merge(ex, on="subject", how="left", validate="one_to_one")
        frames[name] = df
        iccs[name] = day_icc(day_df[day_df["subject"].isin(set(df["subject"]))])
    return frames, iccs


def variants(noise_draws: int) -> dict:
    v = {"v3": []}
    for k in DECONV + FRACTAL + EXTRA:
        v[f"+{k}"] = [k]
    v["+Deconv(5)"] = DECONV
    v["+Fractal(6)"] = FRACTAL
    v["+FractalCompact(3)"] = ["delta_H", "A_30m", "A_2h"]
    v["+All(11)"] = DECONV + FRACTAL
    for i in range(noise_draws):
        v[f"+noise{i}"] = [f"__noise{i}"]
    return v


def run(args):
    device = torch.device(args.device)
    print("Computing pretrain priors ...", flush=True)
    mu = pretrain_prior()
    print(mu.to_string(), flush=True)
    var_defs = variants(args.noise_draws)
    rows, icc_out, frames_cache = [], None, {}
    for ck_name, ck_path in CKPTS.items():
        ckpt = torch.load(ROOT / ck_path, map_location=device, weights_only=False)
        model = GlucoFMStyleJEPA(**ckpt.get("model_config", {})).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        frames, iccs = build_cohort_frames(model, device, mu)
        icc_out = icc_out or iccs
        frames_cache[ck_name] = frames
        for cname, df in frames.items():
            X_v3 = np.stack(df["model_embedding"].values)
            rng = np.random.default_rng(1000 + list(CKPTS).index(ck_name))
            for i in range(args.noise_draws):
                df[f"__noise{i}"] = rng.standard_normal(len(df))
            tasks = list(H.COHORTS[cname]["tasks"])
            if "betacell_homab_low" in df.columns:
                tasks.append("betacell_homab_low")
            for vname, cols in var_defs.items():
                X = X_v3 if not cols else np.hstack([X_v3, df[cols].to_numpy(float)])
                for task in tasks:
                    keep = df[task].notna().values
                    y = df.loc[keep, task].astype(int).values
                    if y.sum() < 3 or (len(y) - y.sum()) < 3:
                        continue
                    for seed in SEEDS:
                        m_ap, _, _, _ = H.probe_task(X[keep], y, seed=seed)
                        rows.append({"ckpt": ck_name, "variant": vname, "cohort": cname, "task": task,
                                     "seed": seed, "pr_auc": m_ap, "n": int(len(y)), "n_pos": int(y.sum()),
                                     "exploratory": task == "betacell_homab_low"})
            print(f"[{ck_name}] {cname} done", flush=True)

    res = pd.DataFrame(rows)
    out_dir = ROOT / "models" / "eval" / "deconv_fractal"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "results_long.csv", index=False)

    # Orthogonality: subject-level |r| vs v3 functionals + R^2 from v3 12-D (pooled cohorts, s42)
    func_names = ["mean", "std", "pct_lt70", "pct_gt180", "max_dg_dt", "noc_mean", "acf_30m", "acf_int_3h"]
    pooled = pd.concat(frames_cache["s42"].values(), ignore_index=True)
    E = np.stack(pooled["model_embedding"].values)
    F = pd.DataFrame(E[:, 4:], columns=func_names)
    orth = {}
    for k in ALL_OPS:
        x = pooled[k].to_numpy(float)
        corr = {f: float(np.corrcoef(x, F[f])[0, 1]) for f in func_names}
        top = max(corr, key=lambda f: abs(corr[f]))
        A_ = np.hstack([E, np.ones((len(E), 1))])
        beta, *_ = np.linalg.lstsq(A_, x, rcond=None)
        r2 = 1 - np.sum((x - A_ @ beta) ** 2) / np.sum((x - x.mean()) ** 2)
        orth[k] = {"max_abs_r_func": abs(corr[top]), "max_r_with": top, "r_signed": corr[top],
                   "r2_from_v3_12d": float(r2)}
    # Univariate label association (subject-level point-biserial r, s42 frames)
    assoc = {}
    for cname, df in frames_cache["s42"].items():
        tasks = list(H.COHORTS[cname]["tasks"]) + (["betacell_homab_low"] if "betacell_homab_low" in df else [])
        for task in tasks:
            keep = df[task].notna()
            y = df.loc[keep, task].astype(float).values
            assoc[f"{cname}/{task}"] = {k: float(np.corrcoef(df.loc[keep, k].astype(float), y)[0, 1])
                                        for k in ALL_OPS}
    (out_dir / "diagnostics.json").write_text(json.dumps(
        {"prior_mu": mu.to_dict(), "icc": icc_out, "orthogonality": orth, "label_assoc": assoc}, indent=2))
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--noise-draws", type=int, default=3)
    run(ap.parse_args())
