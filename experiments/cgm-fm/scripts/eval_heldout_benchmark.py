#!/usr/bin/env python
"""
Locked Held-out Benchmark (v1) -- Oct 23 specification:
  1. One frozen, well-stratified held-out validation benchmark (144 subjects across
     CGMacros N=45, Hall N=57, and Shanghai Held-Out Split N=42) that never changes
     as pretraining data scales (379 public pretrain subjects -> AI-READI -> private data).
  2. Demographic & subgroup distribution audit (Age, Sex, Race/Ethnicity, BMI, Glycemic status).
  3. Track 1 -- Short-Horizon Glucose Forecasting (Priority #1):
     - Short input windows (2h = 24 slots and 6h = 72 slots, plus 24h context)
     - Predicting 30-min, 60-min, and 120-min ahead glucose (RMSE & MAE in mg/dL)
     - Evaluated overall and on high-swing / postprandial excursion windows (rate >= 15 mg/dL/30m)
     - Compares: Persistence (last value), Damped Linear Trend, Ridge on raw lookback,
       and Ridge on frozen A3 Encoder patch tokens + lookback.
  4. Track 2 -- Insulin Resistance (IR) & Core Phenotypes (Priority #2):
     - Evaluated on both 1-day (24h window) and 5-day (up to 5x24h subject window) horizons
     - Compares:
         a) 6-stat Control (no learning)
         b) Direct Supervised Classifier from raw 24h glucose curve / quantiles (the
            "no encoder at all, directly classify phenotypes from 24h / 5d CGM" baseline)
         c) Pure Frozen 128-D A3 Encoder (no handcrafted stats)
         d) CGM-FM v3 (4 encoder PCs + 8 stats)
     - Reports Demographic Subgroup AUCs (by Sex, Age <50 vs >=50, and Race/Ethnicity on CGMacros).
"""
from __future__ import annotations

import json
import glob
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA, decompose, patchify  # noqa: E402
from cgmfm.splits import load_split  # noqa: E402
from eval_harness import _at_least  # noqa: E402

CHECKPOINTS = {
    "s42": "models/checkpoints/a3_masktoken_s42/best.pt",
    "s0": "models/checkpoints/a3_masktoken_s0/best.pt",
    "s1": "models/checkpoints/a3_masktoken_s1/best.pt",
}


def load_benchmark_metadata() -> pd.DataFrame:
    """Unified demographic + Insulin Resistance table across all 144 held-out eval subjects."""
    rows = []

    # 1. CGMacros (N=45)
    bio = pd.read_csv(ROOT / "data" / "raw" / "cgmacros" / "extracted" / "CGMacros" / "bio.csv")
    bio.columns = [c.strip() for c in bio.columns]
    for _, r in bio.iterrows():
        sid = f"cgmacros_{int(r['subject']):03d}"
        ins = pd.to_numeric(r["Insulin"], errors="coerce")
        fpg = pd.to_numeric(r["Fasting GLU - PDL (Lab)"], errors="coerce")
        homa = (ins * fpg / 405.0) if pd.notna(ins) and pd.notna(fpg) else np.nan
        a1c = pd.to_numeric(r["A1c PDL (Lab)"], errors="coerce")
        race_raw = str(r["Self-identify"]).strip()
        race = "Black / African American" if "African" in race_raw else race_raw
        rows.append({
            "subject": sid,
            "cohort": "cgmacros",
            "age": float(r["Age"]),
            "sex": str(r["Gender"]).strip().upper(),
            "race": race,
            "bmi": float(r["BMI"]),
            "homa_ir": float(homa) if pd.notna(homa) else np.nan,
            "ir_std_25": float(homa >= 2.5) if pd.notna(homa) else np.nan,
            "ir_gfm_29": float(homa > 2.9) if pd.notna(homa) else np.nan,
            "diabetes_or_pre": float(a1c >= 5.7) if pd.notna(a1c) else np.nan,
        })

    # 2. Hall 2018 (N=57)
    con = sqlite3.connect(ROOT / "data" / "raw" / "hall_2018" / "s014_glucotype_clinical.sqlite")
    hall = pd.read_sql("SELECT * FROM clinical", con)
    con.close()
    for _, r in hall.iterrows():
        sid = "hall_" + str(r["userID"])
        sspg = pd.to_numeric(r["SSPG"], errors="coerce")
        ins = pd.to_numeric(r["insulin"], errors="coerce")
        fbg = pd.to_numeric(r["FBG"], errors="coerce")
        homa = (ins * fbg / 405.0) if pd.notna(ins) and pd.notna(fbg) else np.nan
        ir_25 = float(sspg >= 120) if pd.notna(sspg) else (float(homa >= 2.5) if pd.notna(homa) else np.nan)
        ir_29 = float(sspg > 120) if pd.notna(sspg) else (float(homa > 2.9) if pd.notna(homa) else np.nan)
        diag = str(r["diagnosis"]).strip().lower()
        rows.append({
            "subject": sid,
            "cohort": "hall",
            "age": float(r["Age"]) if pd.notna(r["Age"]) else np.nan,
            "sex": "Unknown",
            "race": "Unknown",
            "bmi": float(r["BMI"]) if pd.notna(r["BMI"]) else np.nan,
            "homa_ir": float(homa) if pd.notna(homa) else np.nan,
            "ir_std_25": ir_25,
            "ir_gfm_29": ir_29,
            "diabetes_or_pre": 0.0 if diag == "non-diabetic" else 1.0,
        })

    # 3. Shanghai Held-Out Eval Split (N=42: 30 T2DM + 12 T1DM)
    split = load_split(ROOT / "research/splits/shanghai_t2dm_v1.json")
    eval_ids = set(split["eval_ids"])
    for pat in ["Shanghai_T1DM_Summary.xlsx", "Shanghai_T2DM_Summary.xlsx"]:
        matches = glob.glob(str(ROOT / "data" / "raw" / "shanghai_t1dm_t2dm" / "extracted" / "**" / pat), recursive=True)
        cohort_tag = "T1DM" if "T1DM" in pat else "T2DM"
        df = pd.read_excel(matches[0])
        df["subject"] = "shanghai_" + cohort_tag + "_" + df["Patient Number"].str.split("_").str[0]
        df = df.drop_duplicates(subset="subject", keep="first")
        for _, r in df.iterrows():
            sid = r["subject"]
            if sid not in eval_ids:
                continue
            ins_pmol = pd.to_numeric(r["Fasting Insulin (pmol/L)"], errors="coerce")
            fpg = pd.to_numeric(r["Fasting Plasma Glucose (mg/dl)"], errors="coerce")
            homa = ((ins_pmol / 6.945) * fpg / 405.0) if pd.notna(ins_pmol) and pd.notna(fpg) else np.nan
            g = r["Gender (Female=1, Male=2)"]
            sex = "F" if g == 1 else ("M" if g == 2 else "Unknown")
            bmi = pd.to_numeric(r["BMI (kg/m2)"], errors="coerce")
            rows.append({
                "subject": sid,
                "cohort": "shanghai_split",
                "age": float(r["Age (years)"]),
                "sex": sex,
                "race": "East Asian (Chinese)",
                "bmi": float(bmi) if pd.notna(bmi) else np.nan,
                "homa_ir": float(homa) if pd.notna(homa) else np.nan,
                "ir_std_25": float(homa >= 2.5) if pd.notna(homa) else np.nan,
                "ir_gfm_29": float(homa > 2.9) if pd.notna(homa) else np.nan,
                "diabetes_or_pre": 1.0,
            })

    return pd.DataFrame(rows)


def extract_forecasting_pairs(values: np.ndarray, mask: np.ndarray, sids: np.ndarray,
                              input_slots: int, horizon_slots: int, stride: int = 6):
    """Extract contiguous (history, target) segments within each day where history and target are observed."""
    X_hist, y_target, g_sid, is_swing = [], [], [], []
    for day_v, day_m, sid in zip(values, mask, sids):
        for t in range(input_slots, 288 - horizon_slots, stride):
            hist_m = day_m[t - input_slots:t]
            if hist_m.mean() < 0.8 or not day_m[t - 1] or not day_m[t + horizon_slots - 1]:
                continue
            # Interpolate any isolated missing slots inside the short lookback window
            idx = np.arange(input_slots)
            hist_v = np.interp(idx, idx[hist_m], day_v[t - input_slots:t][hist_m])
            target_v = float(day_v[t + horizon_slots - 1])
            # Rate of change over the last 30 mins (6 slots)
            recent_delta = abs(hist_v[-1] - hist_v[max(0, len(hist_v) - 7)])
            X_hist.append(hist_v)
            y_target.append(target_v)
            g_sid.append(sid)
            is_swing.append(recent_delta >= 15.0)
    return np.asarray(X_hist), np.asarray(y_target), np.asarray(g_sid), np.asarray(is_swing)


@torch.no_grad()
def encode_patch_prefix(model: GlucoFMStyleJEPA, values: np.ndarray, mask: np.ndarray, sids: np.ndarray,
                        input_slots: int, horizon_slots: int, stride: int = 12):
    """Causal prefix encoding: mask out all future slots >= t before running the encoder,
    so there is zero future leakage, and extract the last visible hour token + raw lookback."""
    X_enc, X_hist, y_target, g_sid, is_swing = [], [], [], [], []
    for day_v, day_m, sid in zip(values, mask, sids):
        for t in range(max(input_slots, 24), 288 - horizon_slots, stride):
            if t % 12 != 0:
                continue
            hist_m = day_m[t - input_slots:t]
            if hist_m.mean() < 0.8 or not day_m[t - 1] or not day_m[t + horizon_slots - 1]:
                continue
            idx = np.arange(input_slots)
            hist_v = np.interp(idx, idx[hist_m], day_v[t - input_slots:t][hist_m])
            # Build strictly causal prefix day (zero out mask at >= t)
            m_causal = np.zeros(288, dtype=bool)
            m_causal[:t] = day_m[:t]
            v_norm = np.where(m_causal, (day_v - 120.0) / 40.0, 0.0)
            vt = torch.from_numpy(v_norm[None, :]).float()
            mt = torch.from_numpy(m_causal[None, :]).bool()
            tokens = model.target_encoder.embed_tokens(vt, mt)
            ctx = model.target_encoder.encode_tokens(tokens)[0].numpy()  # (48, 128)
            patch_idx = (t // 12) - 1
            feat = np.concatenate([ctx[patch_idx], ctx[24 + patch_idx], hist_v[-12:]])
            X_enc.append(feat)
            X_hist.append(hist_v)
            y_target.append(float(day_v[t + horizon_slots - 1]))
            g_sid.append(sid)
            is_swing.append(abs(hist_v[-1] - hist_v[max(0, len(hist_v) - 7)]) >= 15.0)
    return np.asarray(X_enc), np.asarray(X_hist), np.asarray(y_target), np.asarray(g_sid), np.asarray(is_swing)


def eval_forecasting_track(model: GlucoFMStyleJEPA, eval_shards: dict[str, tuple]):
    """Run Track 1 (Short-Horizon Glucose Forecasting) across CGMacros and Hall (5-min CGM)."""
    results = []
    for cohort in ["cgmacros", "hall"]:
        values, mask, sids = eval_shards[cohort]
        for input_h, input_slots in [(2, 24), (6, 72)]:
            for hor_min, hor_slots in [(30, 6), (60, 12), (120, 24)]:
                X_enc, X_hist, y, groups, swing = encode_patch_prefix(
                    model, values, mask, sids, input_slots, hor_slots, stride=12
                )
                # 5-fold subject-grouped CV
                uniq_s = pd.unique(groups)
                fold_id = {s: i % 5 for i, s in enumerate(uniq_s)}
                f_arr = np.array([fold_id[s] for s in groups])

                pred_persist = X_hist[:, -1]
                slope = (X_hist[:, -1] - X_hist[:, -4]) / 3.0
                pred_trend = np.clip(X_hist[:, -1] + 0.5 * hor_slots * slope, 40.0, 400.0)
                pred_ridge_raw = np.zeros_like(y)
                pred_ridge_enc = np.zeros_like(y)

                for fold in range(5):
                    tr, te = f_arr != fold, f_arr == fold
                    sc1 = StandardScaler().fit(X_hist[tr])
                    r1 = Ridge(alpha=10.0).fit(sc1.transform(X_hist[tr]), y[tr])
                    pred_ridge_raw[te] = r1.predict(sc1.transform(X_hist[te]))

                    sc2 = StandardScaler().fit(X_enc[tr])
                    r2 = Ridge(alpha=100.0).fit(sc2.transform(X_enc[tr]), y[tr])
                    pred_ridge_enc[te] = r2.predict(sc2.transform(X_enc[te]))

                def rmse(p, sel=slice(None)):
                    return round(float(np.sqrt(np.mean((p[sel] - y[sel]) ** 2))), 2)

                def mae(p, sel=slice(None)):
                    return round(float(np.mean(np.abs(p[sel] - y[sel]))), 2)

                results.append({
                    "cohort": cohort,
                    "input_hours": input_h,
                    "horizon_min": hor_min,
                    "n_windows": int(len(y)),
                    "n_swing_windows": int(swing.sum()),
                    "rmse_persistence": rmse(pred_persist),
                    "rmse_damped_trend": rmse(pred_trend),
                    "rmse_direct_ridge": rmse(pred_ridge_raw),
                    "rmse_encoder_plus_lookback": rmse(pred_ridge_enc),
                    "mae_direct_ridge": mae(pred_ridge_raw),
                    "mae_encoder_plus_lookback": mae(pred_ridge_enc),
                    "swing_rmse_persistence": rmse(pred_persist, swing),
                    "swing_rmse_direct_ridge": rmse(pred_ridge_raw, swing),
                    "swing_rmse_encoder_plus_lookback": rmse(pred_ridge_enc, swing),
                })
    return results


def direct_curve_features(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The 'no encoder at all' direct classification feature vector from a 24h window:
    24 hourly means + 10 glucose quantiles + 6 rate-of-change quantiles + 6 standard stats = 46-D."""
    out = []
    for v, m in zip(values, mask):
        g = v[m]
        if len(g) < 12:
            out.append(np.zeros(46))
            continue
        hourly = []
        for h in range(24):
            mh = m[h * 12:(h + 1) * 12]
            vh = v[h * 12:(h + 1) * 12][mh]
            hourly.append(float(vh.mean()) if len(vh) > 0 else float(g.mean()))
        qs = np.percentile(g, [5, 10, 25, 50, 75, 90, 95, 99])
        diffs = np.diff(g)
        dqs = np.percentile(diffs, [5, 10, 25, 75, 90, 95]) if len(diffs) > 5 else np.zeros(6)
        mu, sd = float(g.mean()), float(g.std())
        ctrl = [mu, sd, sd / max(mu, 1e-3), float((g < 70).mean()),
                float(((g >= 70) & (g <= 180)).mean()), float((g > 180).mean()),
                float((g > 140).mean()), float((g > 250).mean())]
        out.append(np.concatenate([hourly, qs, dqs, ctrl]))
    return np.asarray(out)


def control6(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = []
    for v, m in zip(values, mask):
        g = v[m]
        mu, sd = float(g.mean()), float(g.std())
        out.append([mu, sd, sd / max(mu, 1e-3), float((g < 70).mean()),
                    float(((g >= 70) & (g <= 180)).mean()), float((g > 180).mean())])
    return np.asarray(out)


@torch.no_grad()
def encode_all(models: dict, values: np.ndarray, mask: np.ndarray):
    vn = np.where(mask, (values - 120.0) / 40.0, 0.0)
    vt = torch.from_numpy(vn).float()
    mt = torch.from_numpy(mask).bool()
    v3_list, raw_list = [], []
    for m in models.values():
        v3_list.append(m.encode(vt, mt).numpy())
        raw_list.append(m.encode(vt, mt, pca_path=None).numpy())
    return np.mean(v3_list, axis=0), np.mean(raw_list, axis=0)


def eval_ir_and_subgroups(models: dict, eval_shards: dict, meta: pd.DataFrame):
    """Evaluate Insulin Resistance on 1-day (24h window) and 5-day horizons, plus demographic subgroups."""
    meta_idx = meta.set_index("subject")
    ir_results = []
    subgroup_rows = []

    for cohort in ["cgmacros", "hall", "shanghai_split"]:
        values, mask, sids = eval_shards[cohort]
        keep_cov = np.array([m.sum() >= 24 for m in mask])
        values, mask, sids = values[keep_cov], mask[keep_cov], sids[keep_cov]

        X_ctrl = control6(values, mask)
        X_direct = direct_curve_features(values, mask)
        X_v3, X_raw128 = encode_all(models, values, mask)

        for label_col, label_name in [("ir_std_25", "IR (HOMA>=2.5 / SSPG>=120)"),
                                      ("ir_gfm_29", "IR_GlucoFM (HOMA>2.9 / SSPG>120)")]:
            lab = meta_idx[label_col].reindex(sids)
            valid = lab.notna().values
            yv = lab.values[valid].astype(int)
            gv = sids[valid]

            reps_w = {
                "control_6stat": X_ctrl[valid],
                "direct_classifier_no_encoder": X_direct[valid],
                "pure_encoder_128d": X_raw128[valid],
                "cgmfm_v3": X_v3[valid],
            }

            # 1) 1-day (24h window) scoring
            win_scores = {}
            for rname, Xw in reps_w.items():
                aps = []
                for seed in range(10):
                    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                    for tr, te in cv.split(Xw, yv, gv):
                        if len(np.unique(yv[te])) < 2:
                            continue
                        sc = StandardScaler().fit(Xw[tr])
                        clf = LogisticRegression(max_iter=1000, C=0.2 if "direct" in rname else 1.0,
                                                 class_weight="balanced", random_state=0)
                        clf.fit(sc.transform(Xw[tr]), yv[tr])
                        p = clf.predict_proba(sc.transform(Xw[te]))[:, 1]
                        aps.append(average_precision_score(yv[te], p))
                win_scores[rname] = round(100 * float(np.mean(aps)), 2)

            # 2) 5-day window per subject (5 x 24h window setting)
            subj = pd.unique(gv)
            ys = np.array([yv[gv == s][0] for s in subj])
            subj_scores = {}
            oof_probs_v3 = np.zeros(len(subj))
            oof_counts = np.zeros(len(subj))

            for rname, Xw in reps_w.items():
                # Pool up to first 5 days per subject
                Xs = np.stack([Xw[gv == s][:5].mean(axis=0) for s in subj])
                aps = []
                for seed in range(10):
                    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                    for tr, te in cv.split(Xs, ys):
                        sc = StandardScaler().fit(Xs[tr])
                        clf = LogisticRegression(max_iter=1000, C=0.2 if "direct" in rname else 1.0,
                                                 class_weight="balanced", random_state=0)
                        clf.fit(sc.transform(Xs[tr]), ys[tr])
                        p = clf.predict_proba(sc.transform(Xs[te]))[:, 1]
                        aps.append(average_precision_score(ys[te], p))
                        if rname == "cgmfm_v3":
                            oof_probs_v3[te] += p
                            oof_counts[te] += 1
                subj_scores[rname] = round(100 * float(np.mean(aps)), 2)

            ir_results.append({
                "cohort": cohort,
                "label": label_name,
                "n_subjects": int(len(subj)),
                "n_pos": int(ys.sum()),
                "n_windows": int(len(yv)),
                "window_24h_pr_auc": win_scores,
                "multiday_5d_pr_auc": subj_scores,
            })

            # Subgroup audit on standard IR (5-day OOF predictions)
            if label_col == "ir_std_25":
                oof_p = oof_probs_v3 / np.maximum(oof_counts, 1)
                df_sub = pd.DataFrame({
                    "subject": subj, "y": ys, "prob": oof_p,
                    "sex": [meta_idx.loc[s, "sex"] for s in subj],
                    "age_group": ["<50" if meta_idx.loc[s, "age"] < 50 else ">=50" for s in subj],
                    "race": [meta_idx.loc[s, "race"] for s in subj],
                })
                for col in ["sex", "age_group", "race"]:
                    for val, grp in df_sub.groupby(col):
                        if val == "Unknown" or len(grp) < 5 or grp["y"].nunique() < 2:
                            continue
                        subgroup_rows.append({
                            "cohort": cohort,
                            "grouping": col,
                            "subgroup": val,
                            "n": int(len(grp)),
                            "n_pos": int(grp["y"].sum()),
                            "pr_auc": round(100 * float(average_precision_score(grp["y"], grp["prob"])), 1),
                            "roc_auc": round(100 * float(roc_auc_score(grp["y"], grp["prob"])), 1),
                        })

    return ir_results, subgroup_rows


def main():
    meta = load_benchmark_metadata()
    print(f"Loaded benchmark metadata for {len(meta)} held-out evaluation subjects across 3 cohorts.")
    print(meta.groupby(["cohort", "sex"]).size())

    models = {}
    for tag, rel in CHECKPOINTS.items():
        ckpt = torch.load(ROOT / rel, map_location="cpu", weights_only=False)
        m = GlucoFMStyleJEPA(**ckpt.get("model_config", {}))
        m.load_state_dict(ckpt["model"])
        models[tag] = m.eval()

    split = load_split(ROOT / "research/splits/shanghai_t2dm_v1.json")
    sh_eval_ids = set(split["eval_ids"])

    eval_shards = {}
    for name, path in [("cgmacros", "data/processed/cgmacros.npz"),
                       ("hall", "data/processed/hall_2018.npz"),
                       ("shanghai_split", "data/processed/shanghai.npz")]:
        a = np.load(ROOT / path, allow_pickle=True)
        v, m, s = a["values"], a["mask"].astype(bool), a["subject_id"].astype(str)
        if name == "shanghai_split":
            keep = np.array([x in sh_eval_ids for x in s])
            v, m, s = v[keep], m[keep], s[keep]
        eval_shards[name] = (v, m, s)

    print("\nRunning Track 1: Short-Horizon Glucose Forecasting...")
    forecast_res = eval_forecasting_track(models["s42"], eval_shards)
    for r in forecast_res:
        print(f"  [{r['cohort']:8s}] in={r['input_hours']}h -> +{r['horizon_min']:3d}m (n={r['n_windows']:4d}) "
              f"RMSE: persist={r['rmse_persistence']:5.2f} | direct_ridge={r['rmse_direct_ridge']:5.2f} "
              f"| enc+lookback={r['rmse_encoder_plus_lookback']:5.2f} "
              f"| swing_RMSE: persist={r['swing_rmse_persistence']:5.2f} -> enc={r['swing_rmse_encoder_plus_lookback']:5.2f}")

    print("\nRunning Track 2: Insulin Resistance (24h vs 5-day) & Demographic Subgroups...")
    ir_res, sub_res = eval_ir_and_subgroups(models, eval_shards, meta)
    for r in ir_res:
        print(f"  [{r['cohort']:14s}] {r['label']:34s} (N={r['n_subjects']:2d}, pos={r['n_pos']:2d}) "
              f"| 24h: {r['window_24h_pr_auc']} | 5-day: {r['multiday_5d_pr_auc']}")

    print("\nDemographic Subgroups (IR 5-day):")
    for s in sub_res:
        print(f"  [{s['cohort']:14s}] {s['grouping']:9s}={s['subgroup']:24s} n={s['n']:2d} (pos={s['n_pos']:2d}) "
              f"PR-AUC={s['pr_auc']:5.1f}%  ROC-AUC={s['roc_auc']:5.1f}%")

    out_json = ROOT / "research" / "figures" / "heldout_benchmark_v1.json"
    out_json.write_text(json.dumps({
        "benchmark_version": "heldout_benchmark_v1",
        "n_eval_subjects": int(len(meta)),
        "demographics_summary": {
            "by_cohort_counts": meta.groupby("cohort").size().to_dict(),
            "sex_counts": meta["sex"].value_counts().to_dict(),
            "race_counts": meta["race"].value_counts().to_dict(),
            "age_range": [float(meta["age"].min()), float(meta["age"].max()), round(float(meta["age"].mean()), 1)],
        },
        "track1_forecasting": forecast_res,
        "track2_insulin_resistance": ir_res,
        "demographic_subgroups": sub_res,
    }, indent=2) + "\n")
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
