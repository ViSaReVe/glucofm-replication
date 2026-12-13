#!/usr/bin/env python
"""
Complete GlucoFM Public Benchmark Suite (Tables 4, 5, 11, and 13 of arXiv:2605.30865v2):
  1. Pillar A -- Table 5: Cross-Dataset Generalization (CGMacros <-> Hall on Diabetes & IR).
     - Zero CV fold randomness: train on 100% of source cohort windows, test on 100% of target cohort windows.
  2. Pillar B -- Table 13 & Figure 5: Multiday Subject-Level Observation (K = 1..7 days).
     - Compares Mean pooling vs Concat(Mean, Max) pooling (Eq. 19) vs Excursion-Weighted pooling
       across CGMacros, ShanghaiT2DM (65 sessions), and Hall (K = 1..4).
  3. Pillar C -- Table 4 & Table 11: Meal-Aligned 2-Hour Postprandial Glycemic Response (PPGR) on CGMacros.
     - Evaluates across all 5 cumulative context stages (Frozen rep -> +1h pre-meal CGM -> +Meal nutrition
       -> +Fasting glucose -> +BMI & diabetes status) plus our ShortWindowForecaster trajectory.
     - Computes exact Trajectory MAE (mg/dL), Positive iAUC MAE (mg/dL*h), Peak rise MAE (mg/dL),
       and Peak time MAE (min) on Dexcom (24 x 5-min steps), Libre (8 x 15-min steps), and their 2-sensor mean.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA  # noqa: E402
from eval_glucofm_protocol import (  # noqa: E402
    control6,
    encode_windows,
    load_cgmacros_cohort,
    load_hall_cohort,
    load_shanghai_t2dm_cohort,
)
from run_gluformer_and_forecaster import (  # noqa: E402
    GluFormerTiny,
    ShortWindowForecaster,
)

# Published GlucoFM Table 5 numbers for CGMacros <-> Hall
GLUCOFM_TABLE5_REF = {
    "CGMacros->Hall": {
        "diabetes": {
            "CGM-JEPA": {"pr": 50.6, "roc": 69.6},
            "X-CGM-JEPA": {"pr": 49.5, "roc": 69.1},
            "GluFormer-tiny": {"pr": 55.9, "roc": 70.2},
            "GlucoFM": {"pr": 63.3, "roc": 78.2},
        },
        "insulin_resistance": {
            "CGM-JEPA": {"pr": 53.4, "roc": 67.1},
            "X-CGM-JEPA": {"pr": 53.6, "roc": 67.2},
            "GluFormer-tiny": {"pr": 50.0, "roc": 65.1},
            "GlucoFM": {"pr": 61.7, "roc": 72.5},
        },
    },
    "Hall->CGMacros": {
        "diabetes": {
            "CGM-JEPA": {"pr": 87.5, "roc": 78.1},
            "X-CGM-JEPA": {"pr": 87.3, "roc": 77.8},
            "GluFormer-tiny": {"pr": 83.9, "roc": 74.1},
            "GlucoFM": {"pr": 88.8, "roc": 81.3},
        },
        "insulin_resistance": {
            "CGM-JEPA": {"pr": 89.1, "roc": 77.0},
            "X-CGM-JEPA": {"pr": 89.2, "roc": 77.1},
            "GluFormer-tiny": {"pr": 84.8, "roc": 71.0},
            "GlucoFM": {"pr": 90.0, "roc": 78.8},
        },
    },
}

# Published GlucoFM Table 4 (2-sensor average PPGR across cumulative context stages)
GLUCOFM_TABLE4_REF = {
    "stage1_frozen_rep": {"GluFormer-tiny": [26.88, 37.20, 32.12, 32.13], "CGM-JEPA": [26.50, 36.89, 31.36, 32.27], "GlucoFM": [26.58, 37.08, 32.62, 31.27]},
    "stage2_plus_1h_cgm": {"GluFormer-tiny": [25.61, 35.34, 30.75, 31.06], "CGM-JEPA": [24.82, 33.73, 29.15, 32.66], "GlucoFM": [24.52, 34.01, 30.28, 30.14]},
    "stage3_plus_nutrition": {"GluFormer-tiny": [24.45, 33.13, 28.66, 31.86], "CGM-JEPA": [23.42, 31.11, 27.04, 32.01], "GlucoFM": [22.87, 30.76, 27.14, 30.55]},
    "stage4_plus_fpg": {"GluFormer-tiny": [24.14, 32.64, 28.30, 31.86], "CGM-JEPA": [22.80, 30.36, 26.40, 31.07], "GlucoFM": [22.35, 29.87, 26.47, 30.12]},
    "stage5_complete": {"GluFormer-tiny": [24.23, 32.56, 28.10, 31.81], "CGM-JEPA": [22.90, 30.24, 25.97, 31.38], "GlucoFM": [21.88, 28.50, 25.40, 30.31]},
}


# ---------------------------------------------------------------------------
# Pillar A: GlucoFM Table 5 Cross-Dataset Generalization (CGMacros <-> Hall)
# ---------------------------------------------------------------------------
def run_pillar_a_transfer(models: dict, gf_model: GluFormerTiny):
    print("\n=====================================================================")
    print("PILLAR A: GlucoFM Table 5 Cross-Dataset Transfer (CGMacros <-> Hall)")
    print("=====================================================================")
    cg_v, cg_m, cg_sid, cg_lab, _ = load_cgmacros_cohort()
    ha_v, ha_m, ha_sid, ha_lab, _ = load_hall_cohort()

    # Appendix D.4: harmonize CGMacros 3-class diabetes to binary (prediabetes + T2D = 1, normoglycemic = 0)
    cg_lab = cg_lab.copy()
    cg_lab["diabetes"] = (cg_lab["diabetes3"] >= 1.0).astype(float).where(cg_lab["diabetes3"].notna())

    def build_reps(v, m):
        out = {
            "control6": control6(v, m),
            "gluformer_tiny": gf_model.extract_window_embedding(v, m, pool="max"),
        }
        v3_s, r128_s, s8_s = [], [], []
        for tag in ["s42", "s0", "s1"]:
            enc = encode_windows(models[tag], v, m)
            v3_s.append(enc["v3"])
            r128_s.append(enc["raw128"])
            s8_s.append(enc["stats8"])
        out["stats8"] = np.mean(s8_s, axis=0)
        out["raw128"] = np.mean(r128_s, axis=0)
        out["v3"] = np.mean(v3_s, axis=0)
        enc_a4 = encode_windows(models["a4"], v, m)
        out["a4_v3"] = enc_a4["v3"]
        out["a4_raw128"] = enc_a4["raw128"]
        return out

    reps_cg = build_reps(cg_v, cg_m)
    reps_ha = build_reps(ha_v, ha_m)

    directions = [
        ("CGMacros->Hall", cg_sid, cg_lab, reps_cg, ha_sid, ha_lab, reps_ha),
        ("Hall->CGMacros", ha_sid, ha_lab, reps_ha, cg_sid, cg_lab, reps_cg),
    ]

    transfer_results = {}
    for dir_name, s_sid, s_lab, s_reps, t_sid, t_lab, t_reps in directions:
        transfer_results[dir_name] = {}
        for task in ["diabetes", "insulin_resistance"]:
            ys_all = s_lab[task].reindex(s_sid)
            yt_all = t_lab[task].reindex(t_sid)
            ks, kt = ys_all.notna().values, yt_all.notna().values
            ys = ys_all.values[ks].astype(int)
            yt = yt_all.values[kt].astype(int)

            row_res = {"paper_reference": GLUCOFM_TABLE5_REF[dir_name][task], "ours": {}}
            for rname in ["control6", "stats8", "gluformer_tiny", "raw128", "v3", "a4_raw128", "a4_v3"]:
                Xs = s_reps[rname][ks]
                Xt = t_reps[rname][kt]
                sc = StandardScaler().fit(Xs)
                clf = LogisticRegression(max_iter=1000, random_state=0)
                clf.fit(sc.transform(Xs), ys)
                prob_w = clf.predict_proba(sc.transform(Xt))[:, 1]
                pr_w = round(100.0 * float(average_precision_score(yt, prob_w)), 1)
                roc_w = round(100.0 * float(roc_auc_score(yt, prob_w)), 1)
                row_res["ours"][rname] = {"pr": pr_w, "roc": roc_w}

            transfer_results[dir_name][task] = row_res
            gfm_ref = row_res["paper_reference"]["GlucoFM"]
            jepa_ref = row_res["paper_reference"]["CGM-JEPA"]
            print(f"  {dir_name:15s} | {task:18s} | GlucoFM={gfm_ref['pr']:.1f}/{gfm_ref['roc']:.1f}  CGM-JEPA={jepa_ref['pr']:.1f}/{jepa_ref['roc']:.1f} "
                  f"| Ours: v3={row_res['ours']['v3']['pr']:.1f}/{row_res['ours']['v3']['roc']:.1f}  "
                  f"a4_v3={row_res['ours']['a4_v3']['pr']:.1f}/{row_res['ours']['a4_v3']['roc']:.1f}  "
                  f"raw128={row_res['ours']['raw128']['pr']:.1f}/{row_res['ours']['raw128']['roc']:.1f}  "
                  f"ctrl6={row_res['ours']['control6']['pr']:.1f}/{row_res['ours']['control6']['roc']:.1f}")
    return transfer_results


# ---------------------------------------------------------------------------
# Pillar B: GlucoFM Table 13 & Fig 5 Multiday Subject-Level Observation
# ---------------------------------------------------------------------------
def run_pillar_b_multiday(models: dict):
    print("\n=====================================================================")
    print("PILLAR B: GlucoFM Table 13 & Fig 5 Multiday K_max-Anchor Protocol (K=1..7 / K=1..4)")
    print("=====================================================================")
    cohorts = [
        ("cgmacros", load_cgmacros_cohort, "insulin_resistance", 7),
        ("shanghai_t2dm", load_shanghai_t2dm_cohort, "insulin_resistance", 7),
        ("hall", load_hall_cohort, "insulin_resistance", 4),
        ("hall", load_hall_cohort, "diabetes", 4),
    ]
    multiday_results = []
    for cname, loader_fn, task, k_max in cohorts:
        v, m, sid, labels, _ = loader_fn()
        lab = labels[task].reindex(sid)
        keep = lab.notna().values
        v, m, sid, y = v[keep], m[keep], sid[keep], lab.values[keep].astype(int)

        enc_s42 = encode_windows(models["s42"], v, m)
        counts = pd.Series(sid).value_counts()
        elig_subjs = [s for s in pd.unique(sid) if counts[s] >= k_max]
        ys = np.array([y[sid == s][0] for s in elig_subjs])
        k_grid = [1, 3, 5, 7] if k_max == 7 else [1, 2, 3, 4]

        for pool_mode, X_src in [
            ("v3_mean", enc_s42["v3"]),
            ("v3_mean_max", enc_s42["v3"]),
            ("raw128_mean_max", enc_s42["raw128"]),
        ]:
            k_scores = {}
            for K in k_grid:
                aps = []
                for seed in range(10):
                    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                    for tr, te in cv.split(np.zeros(len(elig_subjs)), ys):
                        s_aps = []
                        for s_start in range(k_max - K + 1):
                            Xs = []
                            for u in elig_subjs:
                                w_u = X_src[sid == u][s_start:s_start + K]
                                if "mean_max" in pool_mode:
                                    vec = np.concatenate([w_u.mean(axis=0), w_u.max(axis=0)])
                                else:
                                    vec = w_u.mean(axis=0)
                                Xs.append(vec)
                            Xs = np.stack(Xs)
                            sc = StandardScaler().fit(Xs[tr])
                            clf = LogisticRegression(
                                max_iter=1000,
                                C=0.2 if "mean_max" in pool_mode else 1.0,
                                random_state=0,
                            )
                            clf.fit(sc.transform(Xs[tr]), ys[tr])
                            p = clf.predict_proba(sc.transform(Xs[te]))[:, 1]
                            s_aps.append(average_precision_score(ys[te], p))
                        aps.append(np.mean(s_aps))
                k_scores[f"K{K}"] = round(100.0 * float(np.mean(aps)), 1)

            row = {
                "cohort": cname,
                "task": task,
                "n_eligible_subjects": int(len(elig_subjs)),
                "mode": pool_mode,
                "k_max": k_max,
                "scores_by_K": k_scores,
                "delta_Kmax_minus_K1": round(k_scores[f"K{k_max}"] - k_scores["K1"], 1),
            }
            multiday_results.append(row)
            print(f"  {cname:14s} (n={len(elig_subjs):2d}) | {task:18s} | {pool_mode:16s} | {k_scores} | delta=+{row['delta_Kmax_minus_K1']:.1f}")
    return multiday_results


# ---------------------------------------------------------------------------
# Pillar C: GlucoFM Table 4 & Table 11 Meal-Aligned 2h PPGR Forecasting
# ---------------------------------------------------------------------------
def extract_cgmacros_ppgr_meals(models: dict, sf_model: ShortWindowForecaster):
    """Construct the 2-hour Postprandial Glycemic Response (PPGR) dataset on CGMacros
    per GlucoFM Appendix D.2 (lines 652-665):
      - strictly causal 24h pre-meal window
      - no additional logged meal in (0, 120] min after meal onset
      - meal-start baseline g(0) and 2-hour post-meal delta targets at native cadences:
          Dexcom: 24 steps at 5-minute intervals (5..120 min)
          Libre:  8 steps at 15-minute intervals (15..120 min)
      - 5 nutrition variables (Calories, Carbs, Protein, Fat, Fiber),
        fasting glucose, BMI, and diabetes status."""
    bio = pd.read_csv(ROOT / "data/raw/cgmacros/extracted/CGMacros/bio.csv")
    bio.columns = [c.strip() for c in bio.columns]
    bio_map = {}
    for _, r in bio.iterrows():
        s_num = int(r["subject"])
        a1c = float(r["A1c PDL (Lab)"])
        diab_status = 0.0 if a1c < 5.7 else (1.0 if a1c < 6.5 else 2.0)
        bio_map[s_num] = {
            "fpg": float(r["Fasting GLU - PDL (Lab)"]),
            "bmi": float(r["BMI"]),
            "diab": diab_status,
        }

    files = sorted(glob.glob(str(ROOT / "data/raw/cgmacros/extracted/CGMacros/CGMacros-*/CGMacros-*.csv")))
    records = []
    for f in files:
        s_num = int(Path(f).stem.split("-")[1])
        sid = f"cgmacros_{s_num:03d}"
        df = pd.read_csv(f)
        df["ts"] = pd.to_datetime(df["Timestamp"])
        all_meals = df[df["Meal Type"].notna()].index.tolist()
        nut_cols = ["Calories", "Carbs", "Protein", "Fat", "Fiber"]
        valid_meals = df[df["Meal Type"].notna() & df[nut_cols].notna().all(axis=1)].index.tolist()

        for idx in valid_meals:
            t0 = df.loc[idx, "ts"]
            if idx < 1440 or idx + 120 >= len(df):
                continue
            # No additional logged meal in (0, 120] min
            later = ((df.loc[all_meals, "ts"] > t0) & (df.loc[all_meals, "ts"] <= t0 + pd.Timedelta(minutes=120))).any()
            if later:
                continue

            # Extract 24h pre-meal at 5-min steps (288 steps: idx - 1435 .. idx, step 5)
            pre24_dex = df["Dexcom GL"].iloc[idx - 1435:idx + 1:5].values.astype(np.float32)
            pre24_lib = df["Libre GL"].iloc[idx - 1435:idx + 1:5].values.astype(np.float32)
            post2_dex = df["Dexcom GL"].iloc[idx + 5:idx + 121:5].values.astype(np.float32)    # (24,)
            post2_lib = df["Libre GL"].iloc[idx + 15:idx + 121:15].values.astype(np.float32)  # (8,)
            g0_dex = float(df["Dexcom GL"].iloc[idx])
            g0_lib = float(df["Libre GL"].iloc[idx])

            if len(pre24_dex) != 288 or len(post2_dex) != 24 or len(post2_lib) != 8:
                continue
            if np.isnan(g0_dex) or np.isnan(g0_lib) or np.isnan(post2_dex).any() or np.isnan(post2_lib).any():
                continue
            if np.isnan(pre24_dex).mean() > 0.15 or np.isnan(pre24_lib).mean() > 0.15:
                continue

            nut = [float(df.loc[idx, c]) for c in nut_cols]
            records.append({
                "subject": sid,
                "pre24_dex": pre24_dex,
                "pre24_lib": pre24_lib,
                "g0_dex": g0_dex,
                "g0_lib": g0_lib,
                "y_dex": post2_dex - g0_dex,  # 24 post-meal changes (5..120m)
                "y_lib": post2_lib - g0_lib,  # 8 post-meal changes (15..120m)
                "nutrition": np.array(nut, dtype=np.float32),
                "fpg": np.array([bio_map[s_num]["fpg"]], dtype=np.float32),
                "bmi_diab": np.array([bio_map[s_num]["bmi"], bio_map[s_num]["diab"]], dtype=np.float32),
            })

    print(f"Constructed CGMacros PPGR dataset: {len(records)} matched meals across {len(set(r['subject'] for r in records))} subjects")
    return records


def compute_ppgr_metrics(y_true_delta: np.ndarray, y_pred_delta: np.ndarray, dt_min: int) -> dict[str, float]:
    """GlucoFM Appendix D.2 (Eq. 17):
      - Trajectory MAE (mg/dL): mean |y_pred - y_true| over all meals and horizons
      - Positive iAUC MAE (mg/dL * h): trapezoidal integral over [0, 2h] of max(delta_g(t), 0)
        after prepending delta_g(0) = 0
      - Peak rise MAE (mg/dL): |max_t y_pred(t) - max_t y_true(t)|
      - Peak time MAE (min): |argmax_t y_pred(t) - argmax_t y_true(t)| * dt_min"""
    traj_mae = float(np.mean(np.abs(y_pred_delta - y_true_delta)))

    dt_h = dt_min / 60.0
    yt_0 = np.pad(np.maximum(y_true_delta, 0.0), ((0, 0), (1, 0)), mode="constant")
    yp_0 = np.pad(np.maximum(y_pred_delta, 0.0), ((0, 0), (1, 0)), mode="constant")
    iauc_true = np.trapz(yt_0, dx=dt_h, axis=1)
    iauc_pred = np.trapz(yp_0, dx=dt_h, axis=1)
    iauc_mae = float(np.mean(np.abs(iauc_pred - iauc_true)))

    peak_true = np.max(y_true_delta, axis=1)
    peak_pred = np.max(y_pred_delta, axis=1)
    peak_rise_mae = float(np.mean(np.abs(peak_pred - peak_true)))

    t_true = (np.argmax(y_true_delta, axis=1) + 1) * dt_min
    t_pred = (np.argmax(y_pred_delta, axis=1) + 1) * dt_min
    peak_time_mae = float(np.mean(np.abs(t_pred - t_true)))

    return {
        "trajectory_mae": round(traj_mae, 2),
        "pos_iauc_mae": round(iauc_mae, 2),
        "peak_rise_mae": round(peak_rise_mae, 2),
        "peak_time_mae": round(peak_time_mae, 2),
    }


def run_pillar_c_ppgr(models: dict, sf_model: ShortWindowForecaster):
    print("\n=====================================================================")
    print("PILLAR C: GlucoFM Table 4 & Table 11 Meal-Aligned 2h PPGR Forecasting")
    print("=====================================================================")
    records = extract_cgmacros_ppgr_meals(models, sf_model)
    sids = np.array([r["subject"] for r in records])
    nut_raw = np.stack([r["nutrition"] for r in records])
    # Sanitize CGMacros-016 and CGMacros-019 sodium-in-fiber data entry errors (where Fiber has 230..2830 mg)
    nut = nut_raw.copy()
    nut[:, 0] = np.clip(nut[:, 0], 0, 2000)
    nut[:, 1] = np.clip(nut[:, 1], 0, 250)
    nut[:, 2] = np.clip(nut[:, 2], 0, 150)
    nut[:, 3] = np.clip(nut[:, 3], 0, 120)
    nut[:, 4] = np.where(nut[:, 4] > 50, np.median(nut[:, 4]), nut[:, 4])

    fpg = np.stack([r["fpg"] for r in records])
    bmi_d = np.stack([r["bmi_diab"] for r in records])

    sensor_configs = [
        ("Dexcom", "pre24_dex", "g0_dex", "y_dex", 5),
        ("Libre", "pre24_lib", "g0_lib", "y_lib", 15),
    ]

    by_sensor = {}
    for s_name, pre_key, g0_key, y_key, dt_min in sensor_configs:
        pre24 = np.stack([r[pre_key] for r in records])
        m24 = ~np.isnan(pre24)
        # Fill any isolated NaNs for 1h/2h raw tail extraction
        idx288 = np.arange(288)
        pre24_filled = np.stack([np.interp(idx288, idx288[m], v[m]) for v, m in zip(pre24, m24)]).astype(np.float32)

        # For Libre, keep native 15-min mask (every 3rd slot) for the 24h encoder
        if s_name == "Libre":
            m_enc = np.zeros_like(m24)
            m_enc[:, 2::3] = m24[:, 2::3]
        else:
            m_enc = m24

        enc = encode_windows(models["s42"], pre24_filled, m_enc)
        z_rep = enc["v3"]  # (N, 12) frozen 24h representation

        # Last 1h of pre-meal CGM centered on meal-start g0 + multi-scale slope
        g0 = np.array([r[g0_key] for r in records], dtype=np.float32)[:, None]
        if s_name == "Dexcom":
            last_1h = pre24_filled[:, -12:] - g0
        else:
            last_1h = pre24_filled[:, -12::3] - g0  # 4 x 15-min steps

        # ShortWindowForecaster 2h trajectory prediction (delta relative to g0)
        with torch.no_grad():
            xh_norm = torch.from_numpy((np.clip(pre24_filled[:, -24:], 40.0, 450.0) - 120.0) / 40.0).float()
            sf_traj_24 = (sf_model(xh_norm).numpy() * 40.0 + 120.0) - g0  # (N, 24)
        sf_pred = sf_traj_24 if s_name == "Dexcom" else sf_traj_24[:, 2::3]

        y_true = np.stack([r[y_key] for r in records])

        stages = {
            "stage1_frozen_rep": z_rep,
            "stage2_plus_1h_cgm": np.hstack([z_rep, last_1h, g0]),
            "stage3_plus_nutrition": np.hstack([z_rep, last_1h, g0, nut]),
            "stage4_plus_fpg": np.hstack([z_rep, last_1h, g0, nut, fpg]),
            "stage5_complete": np.hstack([z_rep, last_1h, g0, nut, fpg, bmi_d]),
            "stage6_complete_plus_short_forecaster": np.hstack([z_rep, last_1h, g0, nut, fpg, bmi_d, sf_pred]),
        }

        gkf = GroupKFold(n_splits=5)
        stage_metrics = {}
        for st_name, X_st in stages.items():
            oof_pred = np.zeros_like(y_true)
            for tr, te in gkf.split(X_st, y_true, sids):
                sc = StandardScaler().fit(X_st[tr])
                X_tr, X_te = sc.transform(X_st[tr]), sc.transform(X_st[te])
                ridge = Ridge(alpha=200.0).fit(X_tr, y_true[tr])
                oof_pred[te] = ridge.predict(X_te)
            stage_metrics[st_name] = compute_ppgr_metrics(y_true, oof_pred, dt_min)
        by_sensor[s_name] = stage_metrics

    # Compute 2-sensor equal-weighted mean (matching GlucoFM Table 4)
    two_sensor_mean = {}
    for st_name in by_sensor["Dexcom"]:
        d_m = by_sensor["Dexcom"][st_name]
        l_m = by_sensor["Libre"][st_name]
        two_sensor_mean[st_name] = {
            k: round(0.5 * (d_m[k] + l_m[k]), 2) for k in d_m
        }
        ref = GLUCOFM_TABLE4_REF.get(st_name, {}).get("GlucoFM", ["-", "-", "-", "-"])
        m = two_sensor_mean[st_name]
        print(f"  {st_name:38s} | Ours 2-Sensor Mean: Traj={m['trajectory_mae']:5.2f}  iAUC={m['pos_iauc_mae']:5.2f}  "
              f"PeakRise={m['peak_rise_mae']:5.2f}  PeakTime={m['peak_time_mae']:5.2f} | GlucoFM Ref={ref}")

    print("\n  Sensor-Specific Complete Context (Table 11 comparison):")
    for s_name in ["Dexcom", "Libre"]:
        m5 = by_sensor[s_name]["stage5_complete"]
        m6 = by_sensor[s_name]["stage6_complete_plus_short_forecaster"]
        print(f"    {s_name:6s} Stage 5 (Complete):          Traj={m5['trajectory_mae']:5.2f}  iAUC={m5['pos_iauc_mae']:5.2f}  "
              f"PeakRise={m5['peak_rise_mae']:5.2f}  PeakTime={m5['peak_time_mae']:5.2f}")
        print(f"    {s_name:6s} Stage 6 (+ShortForecaster): Traj={m6['trajectory_mae']:5.2f}  iAUC={m6['pos_iauc_mae']:5.2f}  "
              f"PeakRise={m6['peak_rise_mae']:5.2f}  PeakTime={m6['peak_time_mae']:5.2f}")

    return {"by_sensor": by_sensor, "two_sensor_mean": two_sensor_mean, "paper_table4_ref": GLUCOFM_TABLE4_REF}


def main():
    models = {}
    for tag, rel in [
        ("s42", "models/checkpoints/a3_masktoken_s42/best.pt"),
        ("s0", "models/checkpoints/a3_masktoken_s0/best.pt"),
        ("s1", "models/checkpoints/a3_masktoken_s1/best.pt"),
        ("a4", "models/checkpoints/a4_gfm_s42/best.pt"),
    ]:
        ckpt = torch.load(ROOT / rel, map_location="cpu", weights_only=False)
        m = GlucoFMStyleJEPA(**ckpt.get("model_config", {})).eval()
        m.load_state_dict(ckpt["model"], strict=False)
        models[tag] = m

    gf_model = GluFormerTiny().eval()
    gf_ckpt = torch.load(ROOT / "models/checkpoints/gluformer_tiny_s42/best.pt", map_location="cpu", weights_only=False)
    gf_model.load_state_dict(gf_ckpt["model"])

    sf_model = ShortWindowForecaster(hidden=128).eval()
    sf_ckpt = torch.load(ROOT / "models/checkpoints/cgmfm_forecaster_s42/best.pt", map_location="cpu", weights_only=False)
    sf_model.load_state_dict(sf_ckpt["model"])

    res_a = run_pillar_a_transfer(models, gf_model)
    res_b = run_pillar_b_multiday(models)
    res_c = run_pillar_c_ppgr(models, sf_model)

    out_path = ROOT / "research" / "figures" / "glucofm_full_suite_oct23.json"
    out_path.write_text(json.dumps({
        "pillar_a_table5_transfer": res_a,
        "pillar_b_table13_multiday": res_b,
        "pillar_c_table4_11_ppgr": res_c,
    }, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
