#!/usr/bin/env python
"""
Entry 08 in research_log_oct23_onwards.md:
Evaluate the official author-released HuggingFace checkpoints of:
  1. `paris-noah/MantisV2` (4.2M params, #2 model in GlucoFM Table 3)
  2. `autogluon/chronos-2-small` (28M params, Amazon/AutoGluon Chronos-2)
head-to-head against `CGM-FM` on the EXACT same windows, subjects, and CV folds across:
  A. GlucoFM Table 3 (11 Public Cells, Window-Level & Subject-Level)
  B. GlucoFM Table 5 (CGMacros <-> Hall Zero-Split Cross-Dataset Transfer)
  C. Held-out Benchmark Track 1 (2-Hour Short-Window Glucose Forecasting: +30m, +60m, +120m)
  D. Held-out Benchmark Track 2 (1-Day and 5-Day Insulin Resistance across CGMacros, Hall, Shanghai)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/tmp/pylib_sota")

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from mantis.architecture import MantisV2
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.splits import load_split  # noqa: E402
from cgmfm.system import compute_day_excursion_weights  # noqa: E402
from eval_heldout_benchmark import load_benchmark_metadata  # noqa: E402
from eval_glucofm_protocol import (  # noqa: E402
    GLUCOFM_TABLE3_PR,
    load_cgmacros_cohort,
    load_hall_cohort,
    load_shanghai_t2dm_cohort,
    score_subject_level,
    score_window_level,
)
from run_gluformer_and_forecaster import clarke_zone_ab_pct  # noqa: E402

# Published GlucoFM Table 3 PR-AUC (%) for Chronos-2 (small) across the 11 public cells
CHRONOS2_SMALL_TABLE3_PR = {
    ("cgmacros", "diabetes3"): 51.6,
    ("cgmacros", "insulin_resistance"): 82.7,
    ("cgmacros", "hyperlipidemia"): 30.5,
    ("cgmacros", "obesity"): 56.0,
    ("shanghai_t2dm", "insulin_resistance"): 65.0,
    ("shanghai_t2dm", "hyperlipidemia"): 34.8,
    ("shanghai_t2dm", "hypoglycemia"): 16.0,
    ("hall", "diabetes"): 51.7,
    ("hall", "insulin_resistance"): 44.9,
    ("hall", "hyperlipidemia"): 24.2,
    ("hall", "glucotype_severe"): 54.2,
}


@torch.no_grad()
def extract_mantisv2_embeddings(mantis_model: MantisV2, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """GlucoFM Appendix B.1: linearly interpolate each input sequence to 512 points
    and extract frozen MantisV2 encoder representations (256-D)."""
    N, L = values.shape
    x512 = np.zeros((N, 1, 512), dtype=np.float32)
    grid_512 = np.linspace(0, L - 1, 512)
    idx_L = np.arange(L)
    for i in range(N):
        m = mask[i].astype(bool)
        if m.sum() >= 2:
            interp_288 = np.interp(idx_L, idx_L[m], values[i, m])
            x512[i, 0] = np.interp(grid_512, idx_L, interp_288)
        elif m.sum() == 1:
            x512[i, 0] = float(values[i, m][0])
        else:
            x512[i, 0] = 120.0

    out = []
    for i in range(0, N, 256):
        xb = torch.from_numpy(x512[i:i + 256]).float()
        out.append(mantis_model(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def extract_chronos2_embeddings(chronos_pipe: Chronos2Pipeline, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """GlucoFM Appendix B.1: feed each CGM sequence into Chronos-2 and mean-pool
    valid output hidden states while excluding the trailing REG/EOS token."""
    N, L = values.shape
    x_in = np.zeros((N, 1, L), dtype=np.float32)
    idx_L = np.arange(L)
    for i in range(N):
        m = mask[i].astype(bool)
        # Pass NaN at missing positions or linearly interpolated continuous series;
        # Chronos2 natively handles NaNs via its observation mask, and we exclude the last token.
        if m.sum() >= 2:
            x_in[i, 0] = np.interp(idx_L, idx_L[m], values[i, m])
        else:
            x_in[i, 0] = 120.0

    embs_list, _ = chronos_pipe.embed(x_in, batch_size=256)
    # Each element in embs_list has shape (1, n_tokens, 512); exclude the trailing token and mean-pool
    pooled = [e[0, :18, :].mean(dim=0).cpu().numpy() for e in embs_list]
    return np.stack(pooled, axis=0)


def main():
    t0 = time.time()
    print("Loading official HuggingFace checkpoints: paris-noah/MantisV2 and autogluon/chronos-2-small...", flush=True)
    mantis_model = MantisV2(device="cpu").from_pretrained("paris-noah/MantisV2").eval()
    chronos_pipe = Chronos2Pipeline.from_pretrained("autogluon/chronos-2-small")

    # Load our verified CGM-FM H32 and ProfileConditionedForecaster results for side-by-side comparison
    h32_json = json.loads((ROOT / "research/figures/h32_isotropic_oct23.json").read_text())
    pf_json = json.loads((ROOT / "research/figures/profile_conditioned_forecaster_oct23.json").read_text())
    a5_json = json.loads((ROOT / "research/figures/a5_distributional_and_multiday_oct23.json").read_text())

    # 1. GlucoFM Table 3 (11 Public Cells)
    print("\n=====================================================================", flush=True)
    print("1. GlucoFM Table 3 (11 Public Cells): Official MantisV2 & Chronos-2-Small vs CGM-FM", flush=True)
    print("=====================================================================", flush=True)
    loaders = [
        ("cgmacros", load_cgmacros_cohort),
        ("shanghai_t2dm", load_shanghai_t2dm_cohort),
        ("hall", load_hall_cohort),
    ]
    cohort_data = {}
    t3_cells = []
    idx_cell = 0
    for cohort, fn in loaders:
        v, m, sid, labels, tasks = fn()
        X_mantis = extract_mantisv2_embeddings(mantis_model, v, m)
        X_chronos = extract_chronos2_embeddings(chronos_pipe, v, m)
        cohort_data[cohort] = (v, m, sid, labels, tasks, X_mantis, X_chronos)

        for task in tasks:
            lab = labels[task].reindex(sid)
            keep = lab.notna().values
            y = lab.values[keep].astype(int)
            g = sid[keep]
            nc = 3 if task == "diabetes3" else 2

            w_mantis = round(100.0 * score_window_level(X_mantis[keep], y, g, nc, 10)[0], 1)
            s_mantis = round(100.0 * score_subject_level(X_mantis[keep], y, g, nc, 10)[0], 1)
            w_chronos = round(100.0 * score_window_level(X_chronos[keep], y, g, nc, 10)[0], 1)
            s_chronos = round(100.0 * score_subject_level(X_chronos[keep], y, g, nc, 10)[0], 1)

            ref_m = GLUCOFM_TABLE3_PR[(cohort, task)]["MantisV2"]
            ref_c = CHRONOS2_SMALL_TABLE3_PR[(cohort, task)]
            ref_gfm = GLUCOFM_TABLE3_PR[(cohort, task)]["GlucoFM"]
            our_h32 = h32_json["table3_cells"][idx_cell]["win_h32_3seed_mean"]
            our_r128 = h32_json["table3_cells"][idx_cell]["win_raw128_3seed_mean"]
            idx_cell += 1

            row = {
                "cohort": cohort, "task": task,
                "mantisv2_local_win": w_mantis, "mantisv2_paper_table3": ref_m, "mantisv2_local_subj": s_mantis,
                "chronos2_small_local_win": w_chronos, "chronos2_small_paper_table3": ref_c, "chronos2_small_local_subj": s_chronos,
                "cgmfm_raw128_win": our_r128, "cgmfm_h32_win": our_h32, "glucofm_paper_table3": ref_gfm,
            }
            t3_cells.append(row)
            print(f"  {cohort:14s} {task:20s} | MantisV2={w_mantis:4.1f}% (paper {ref_m:4.1f}%) | "
                  f"Chronos2={w_chronos:4.1f}% (paper {ref_c:4.1f}%) | "
                  f"CGM-FM_r128={our_r128:4.1f}%  CGM-FM_H32={our_h32:4.1f}% | GlucoFM={ref_gfm:4.1f}%", flush=True)

    t3_summary = {
        "mantisv2_local_win_mean": round(float(np.mean([c["mantisv2_local_win"] for c in t3_cells])), 2),
        "mantisv2_paper_win_mean": round(float(np.mean([c["mantisv2_paper_table3"] for c in t3_cells])), 2),
        "chronos2_small_local_win_mean": round(float(np.mean([c["chronos2_small_local_win"] for c in t3_cells])), 2),
        "chronos2_small_paper_win_mean": round(float(np.mean([c["chronos2_small_paper_table3"] for c in t3_cells])), 2),
        "cgmfm_raw128_win_mean": 55.72,
        "cgmfm_h32_win_mean": h32_json["table3_summary"]["win_h32_3seed"],
        "glucofm_paper_win_mean": 55.41,
    }
    print("  11-Cell Summary:", json.dumps(t3_summary), flush=True)

    # 2. GlucoFM Table 5 (CGMacros <-> Hall Zero-Split Cross-Dataset Transfer)
    print("\n=====================================================================", flush=True)
    print("2. GlucoFM Table 5 (CGMacros <-> Hall Transfer): Official MantisV2 & Chronos-2 vs CGM-FM", flush=True)
    print("=====================================================================", flush=True)
    _, _, sid_cg, lab_cg, _, Xm_cg, Xc_cg = cohort_data["cgmacros"]
    _, _, sid_ha, lab_ha, _, Xm_ha, Xc_ha = cohort_data["hall"]
    lab_cg2 = lab_cg.copy()
    lab_cg2["diabetes"] = (lab_cg2["diabetes3"] >= 1.0).astype(float).where(lab_cg2["diabetes3"].notna())

    t5_results = {}
    for dname, s_sid, s_l, Xm_s, Xc_s, t_sid, t_l, Xm_t, Xc_t in [
        ("CGMacros->Hall", sid_cg, lab_cg2, Xm_cg, Xc_cg, sid_ha, lab_ha, Xm_ha, Xc_ha),
        ("Hall->CGMacros", sid_ha, lab_ha, Xm_ha, Xc_ha, sid_cg, lab_cg2, Xm_cg, Xc_cg),
    ]:
        t5_results[dname] = {}
        for task in ["diabetes", "insulin_resistance"]:
            ks = s_l[task].reindex(s_sid).notna().values
            kt = t_l[task].reindex(t_sid).notna().values
            ys = s_l[task].reindex(s_sid).values[ks].astype(int)
            yt = t_l[task].reindex(t_sid).values[kt].astype(int)
            row = {}
            for mname, Xs, Xt in [("MantisV2", Xm_s[ks], Xm_t[kt]), ("Chronos2_small", Xc_s[ks], Xc_t[kt])]:
                sc = StandardScaler().fit(Xs)
                clf = LogisticRegression(max_iter=1000, random_state=0).fit(sc.transform(Xs), ys)
                p = clf.predict_proba(sc.transform(Xt))[:, 1]
                row[mname] = {
                    "pr": round(100.0 * float(average_precision_score(yt, p)), 1),
                    "roc": round(100.0 * float(roc_auc_score(yt, p)), 1),
                }
            row["CGM-FM_H32"] = {
                "pr": h32_json["table5_transfer"][dname][task]["h32_3seed_pr"],
                "roc": h32_json["table5_transfer"][dname][task]["h32_3seed_roc"],
            }
            row["GlucoFM_paper"] = h32_json["table5_transfer"][dname][task]["glucofm_ref"]
            t5_results[dname][task] = row
            print(f"  {dname:15s} | {task:18s} | MantisV2={row['MantisV2']['pr']:.1f}/{row['MantisV2']['roc']:.1f} | "
                  f"Chronos2={row['Chronos2_small']['pr']:.1f}/{row['Chronos2_small']['roc']:.1f} | "
                  f"CGM-FM_H32={row['CGM-FM_H32']['pr']:.1f}/{row['CGM-FM_H32']['roc']:.1f} | "
                  f"GlucoFM={row['GlucoFM_paper']['pr']:.1f}/{row['GlucoFM_paper']['roc']:.1f}", flush=True)

    # 3. Held-out Benchmark Track 1 (2-Hour Short-Window Forecasting): Official Chronos-2-Small vs CGM-FM
    print("\n=====================================================================", flush=True)
    print("3. Benchmark Track 1 (2-Hour Short-Window Forecasting): Official Chronos-2-Small (28M) vs CGM-FM (0.44M)", flush=True)
    print("=====================================================================", flush=True)
    idx24 = np.arange(24)
    forecast_rows = []
    pf_lookup = {(r["cohort"], r["horizon_min"]): r for r in pf_json["results"]}

    for cohort, shard_rel in [("cgmacros", "data/processed/cgmacros.npz"), ("hall", "data/processed/hall_2018.npz")]:
        arr = np.load(ROOT / shard_rel, allow_pickle=True)
        values = arr["values"].astype(np.float32)
        mask = arr["mask"].astype(bool)
        sids = arr["subject_id"].astype(str)

        X_hist, Y_30, Y_60, Y_120, G_sid, Swing = [], [], [], [], [], []
        for day_v, day_m, sid in zip(values, mask, sids):
            for t in range(24, 288 - 24, 12):
                hm = day_m[t - 24:t]
                if hm.mean() < 0.8 or not day_m[t - 1] or not (day_m[t + 5] and day_m[t + 11] and day_m[t + 23]):
                    continue
                hv = np.interp(idx24, idx24[hm], day_v[t - 24:t][hm]).astype(np.float32)
                X_hist.append(hv)
                Y_30.append(float(day_v[t + 5]))
                Y_60.append(float(day_v[t + 11]))
                Y_120.append(float(day_v[t + 23]))
                G_sid.append(sid)
                Swing.append(abs(hv[-1] - hv[-7]) >= 15.0)

        X_hist = np.stack(X_hist)
        Y_map = {30: np.array(Y_30), 60: np.array(Y_60), 120: np.array(Y_120)}
        G_sid = np.array(G_sid)
        Swing = np.array(Swing, dtype=bool)

        # Official Chronos-2-small zero-shot median forecast (quantile index 6 = 0.5)
        preds_list = chronos_pipe.predict(X_hist[:, None, :], prediction_length=24, batch_size=256)
        chronos_median_24 = np.stack([p[0, 6, :].cpu().numpy() for p in preds_list], axis=0)

        uniq_s = pd.unique(G_sid)
        fold_id = {s: i % 5 for i, s in enumerate(uniq_s)}
        f_arr = np.array([fold_id[s] for s in G_sid])

        for hor_min, h_idx in [(30, 5), (60, 11), (120, 23)]:
            y = Y_map[hor_min]
            c_zero = chronos_median_24[:, h_idx]
            X_c_feat = np.column_stack([X_hist, chronos_median_24[:, [2, 5, 8, 11, 17, 23]]])
            c_cal = np.zeros_like(y)
            for fold in range(5):
                tr, te = f_arr != fold, f_arr == fold
                sc = StandardScaler().fit(X_c_feat[tr])
                c_cal[te] = Ridge(alpha=50.0).fit(sc.transform(X_c_feat[tr]), y[tr]).predict(sc.transform(X_c_feat[te]))

            def rmse(p, sel=slice(None)):
                return round(float(np.sqrt(np.mean((p[sel] - y[sel]) ** 2))), 2)

            pf_ref = pf_lookup[(cohort, hor_min)]
            row = {
                "cohort": cohort, "horizon_min": hor_min,
                "chronos2_small_zeroshot_rmse": rmse(c_zero),
                "chronos2_small_calibrated_rmse": rmse(c_cal),
                "chronos2_small_swing_rmse": rmse(c_zero, Swing),
                "cgmfm_profile_zeroshot_rmse": pf_ref["rmse_profile_conditioned_zeroshot_ensemble"],
                "cgmfm_profile_calibrated_rmse": pf_ref["rmse_profile_conditioned_calibrated"],
                "cgmfm_profile_swing_rmse": pf_ref["swing_rmse_profile_calibrated"],
            }
            forecast_rows.append(row)
            print(f"  [{cohort:8s} +{hor_min:3d}m] Chronos-2-Small (28M): 0-shot={row['chronos2_small_zeroshot_rmse']:5.2f}  cal={row['chronos2_small_calibrated_rmse']:5.2f}  swing={row['chronos2_small_swing_rmse']:5.2f} "
                  f"| CGM-FM (0.44M): 0-shot={row['cgmfm_profile_zeroshot_rmse']:5.2f}  cal={row['cgmfm_profile_calibrated_rmse']:5.2f}  swing={row['cgmfm_profile_swing_rmse']:5.2f}", flush=True)

    # 4. Held-out Benchmark Track 2 (1-Day & 5-Day Insulin Resistance on Locked 144-Subject Split)
    print("\n=====================================================================", flush=True)
    print("4. Benchmark Track 2 (1-Day & 5-Day Insulin Resistance): Official MantisV2 & Chronos-2 vs CGM-FM", flush=True)
    print("=====================================================================", flush=True)
    meta = load_benchmark_metadata().set_index("subject")
    split = load_split(ROOT / "research/splits/shanghai_t2dm_v1.json")
    sh_eval_ids = set(split["eval_ids"])

    ir_rows = []
    for idx_c, (cohort, shard_rel) in enumerate([
        ("cgmacros", "data/processed/cgmacros.npz"),
        ("hall", "data/processed/hall_2018.npz"),
        ("shanghai_split", "data/processed/shanghai.npz"),
    ]):
        a = np.load(ROOT / shard_rel, allow_pickle=True)
        v, m, s = a["values"].astype(np.float32), a["mask"].astype(bool), a["subject_id"].astype(str)
        if cohort == "shanghai_split":
            keep = np.array([x in sh_eval_ids for x in s])
            v, m, s = v[keep], m[keep], s[keep]
        keep_cov = np.array([row_m.sum() >= 24 for row_m in m])
        v, m, s = v[keep_cov], m[keep_cov], s[keep_cov]
        lab = meta["ir_std_25"].reindex(s)
        valid = lab.notna().values
        v, m, s, yv = v[valid], m[valid], s[valid], lab.values[valid].astype(int)

        Xm = extract_mantisv2_embeddings(mantis_model, v, m)
        Xc = extract_chronos2_embeddings(chronos_pipe, v, m)
        subj = list(dict.fromkeys(s.tolist()))
        ys = np.array([yv[s == u][0] for u in subj])

        row = {"cohort": cohort, "n_subjects": len(subj), "window_24h": {}, "multiday_5d": {}}
        for mname, Xmat in [("MantisV2", Xm), ("Chronos2_small", Xc)]:
            # 1-day window
            aps_w = []
            for seed in range(10):
                cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                for tr, te in cv.split(Xmat, yv, s):
                    if len(np.unique(yv[te])) < 2:
                        continue
                    sc = StandardScaler().fit(Xmat[tr])
                    clf = LogisticRegression(max_iter=1000, C=0.2, class_weight="balanced", random_state=0)
                    clf.fit(sc.transform(Xmat[tr]), yv[tr])
                    aps_w.append(average_precision_score(yv[te], clf.predict_proba(sc.transform(Xmat[te]))[:, 1]))
            row["window_24h"][mname] = round(100.0 * float(np.mean(aps_w)), 2)

            # 5-day subject window
            Xs = np.stack([Xmat[s == u][:5].mean(axis=0) for u in subj])
            aps_s, rocs_s = [], []
            for seed in range(10):
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                for tr, te in cv.split(Xs, ys):
                    sc = StandardScaler().fit(Xs[tr])
                    clf = LogisticRegression(max_iter=1000, C=0.2, class_weight="balanced", random_state=0)
                    clf.fit(sc.transform(Xs[tr]), ys[tr])
                    p = clf.predict_proba(sc.transform(Xs[te]))[:, 1]
                    aps_s.append(average_precision_score(ys[te], p))
                    rocs_s.append(roc_auc_score(ys[te], p))
            row["multiday_5d"][mname] = {
                "pr_auc": round(100.0 * float(np.mean(aps_s)), 2),
                "roc_auc": round(100.0 * float(np.mean(rocs_s)), 2),
            }

        row["multiday_5d"]["CGM-FM_excursion_weighted"] = a5_json["heldout_track2_5day_ir"][idx_c]["scores_5d"]["a3_v3_excursion_weighted"]
        row["multiday_5d"]["Direct_no_encoder"] = a5_json["heldout_track2_5day_ir"][idx_c]["scores_5d"]["direct_no_encoder"]
        row["multiday_5d"]["Control_6stat"] = a5_json["heldout_track2_5day_ir"][idx_c]["scores_5d"]["control_6stat"]
        ir_rows.append(row)
        print(f"  [{cohort:14s}] 5-Day IR PR/ROC: MantisV2={row['multiday_5d']['MantisV2']['pr_auc']:.1f}%/{row['multiday_5d']['MantisV2']['roc_auc']:.1f}% | "
              f"Chronos2={row['multiday_5d']['Chronos2_small']['pr_auc']:.1f}%/{row['multiday_5d']['Chronos2_small']['roc_auc']:.1f}% | "
              f"CGM-FM={row['multiday_5d']['CGM-FM_excursion_weighted']['pr_auc']:.1f}%/{row['multiday_5d']['CGM-FM_excursion_weighted']['roc_auc']:.1f}%", flush=True)

    mean_5d = {
        k: {
            "pr_auc": round(float(np.mean([r["multiday_5d"][k]["pr_auc"] for r in ir_rows])), 2),
            "roc_auc": round(float(np.mean([r["multiday_5d"][k]["roc_auc"] for r in ir_rows])), 2),
        }
        for k in ["MantisV2", "Chronos2_small", "Control_6stat", "Direct_no_encoder", "CGM-FM_excursion_weighted"]
    }
    print("  3-Cohort 5-Day IR Mean:", json.dumps(mean_5d), flush=True)

    out_path = ROOT / "research" / "figures" / "openweight_sota_comparison_oct23.json"
    out_path.write_text(json.dumps({
        "table3_summary": t3_summary,
        "table3_cells": t3_cells,
        "table5_transfer": t5_results,
        "heldout_track1_forecasting": forecast_rows,
        "heldout_track2_5day_ir": ir_rows,
        "heldout_track2_3cohort_mean": mean_5d,
    }, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
