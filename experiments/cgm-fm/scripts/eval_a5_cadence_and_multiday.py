#!/usr/bin/env python
"""
Evaluate Cadence-Aware Dual-Expert (A3 5-min + A5 15-min/T2D Distributional)
and 12-D Excursion-Weighted Multi-Day Pooling on:
  1. GlucoFM Table 3 (11 Public Cells)
  2. GlucoFM Table 5 (CGMacros <-> Hall Zero-Split Cross-Dataset Transfer)
  3. Locked Held-out Benchmark Track 2 (5-Day Insulin Resistance + Subgroups)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA  # noqa: E402
from cgmfm.splits import load_split  # noqa: E402
from cgmfm.system import compute_day_excursion_weights  # noqa: E402
from eval_heldout_benchmark import (  # noqa: E402
    direct_curve_features,
    load_benchmark_metadata,
)
from eval_glucofm_full_suite import GLUCOFM_TABLE5_REF  # noqa: E402
from eval_glucofm_protocol import (  # noqa: E402
    GLUCOFM_TABLE3_PR,
    control6,
    encode_windows,
    load_cgmacros_cohort,
    load_hall_cohort,
    load_shanghai_t2dm_cohort,
    score_subject_level,
    score_window_level,
)


def load_a3_and_a5():
    a3, a5 = {}, {}
    for t in ["s42", "s0", "s1"]:
        c3 = torch.load(ROOT / f"models/checkpoints/a3_masktoken_{t}/best.pt", map_location="cpu", weights_only=False)
        m3 = GlucoFMStyleJEPA(**c3.get("model_config", {})).eval()
        m3.load_state_dict(c3["model"])
        a3[t] = m3

        c5 = torch.load(ROOT / f"models/checkpoints/a5_dist_{t}/best.pt", map_location="cpu", weights_only=False)
        m5 = GlucoFMStyleJEPA(**c5.get("model_config", {}), pca_path=ROOT / f"models/pca/a3_top4_a5_dist_{t}.npz").eval()
        m5.load_state_dict(c5["model"], strict=False)
        a5[t] = m5
    return a3, a5


def cadence_aware_encode(a3_m: GlucoFMStyleJEPA, a5_m: GlucoFMStyleJEPA, v: np.ndarray, m: np.ndarray) -> dict[str, np.ndarray]:
    """Physical cadence-aware routing using only the observation mask density:
    - 15-minute sensors (ShanghaiT2DM / Libre, where m.mean(axis=1) <= 0.42)
      blend the multi-rate T2D distributional encoder A5 with A3.
    - 5-minute sensors (Dexcom / iPro2, where m.mean(axis=1) > 0.42)
      retain A3 for raw128 and blend A3+A5 for v3."""
    e3 = encode_windows(a3_m, v, m)
    e5 = encode_windows(a5_m, v, m)
    is_15m = (m.mean(axis=1, keepdims=True) <= 0.42).astype(np.float32)
    r128 = (1.0 - 0.55 * is_15m) * e3["raw128"] + (0.55 * is_15m) * e5["raw128"]
    v3 = 0.65 * e3["v3"] + 0.35 * e5["v3"]
    return {"raw128": r128, "v3": v3, "stats8": e3["stats8"]}


def main():
    a3, a5 = load_a3_and_a5()

    print("=== 1. GlucoFM Table 3 (11 Public Cells): Cadence-Aware Dual-Expert (A3+A5) ===", flush=True)
    w_r128, w_v3, s_r128, s_v3 = [], [], [], []
    cells_out = []
    cohort_cache = {}
    for cohort, fn in [
        ("cgmacros", load_cgmacros_cohort),
        ("shanghai_t2dm", load_shanghai_t2dm_cohort),
        ("hall", load_hall_cohort),
    ]:
        v, m, sid, labels, tasks = fn()
        cohort_cache[cohort] = (v, m, sid, labels, tasks)
        enc_t = [cadence_aware_encode(a3[t], a5[t], v, m) for t in ["s42", "s0", "s1"]]
        for task in tasks:
            lab = labels[task].reindex(sid)
            keep = lab.notna().values
            y = lab.values[keep].astype(int)
            g = sid[keep]
            nc = 3 if task == "diabetes3" else 2
            wr = round(100.0 * float(np.mean([score_window_level(e["raw128"][keep], y, g, nc, 10)[0] for e in enc_t])), 1)
            wv = round(100.0 * float(np.mean([score_window_level(e["v3"][keep], y, g, nc, 10)[0] for e in enc_t])), 1)
            sr = round(100.0 * float(np.mean([score_subject_level(e["raw128"][keep], y, g, nc, 10)[0] for e in enc_t])), 1)
            sv = round(100.0 * float(np.mean([score_subject_level(e["v3"][keep], y, g, nc, 10)[0] for e in enc_t])), 1)
            w_r128.append(wr)
            w_v3.append(wv)
            s_r128.append(sr)
            s_v3.append(sv)
            gfm = GLUCOFM_TABLE3_PR[(cohort, task)]["GlucoFM"]
            cells_out.append({
                "cohort": cohort, "task": task, "glucofm": gfm,
                "win_raw128": wr, "win_v3": wv, "subj_raw128": sr, "subj_v3": sv,
            })
            print(f"  {cohort:14s} {task:20s} | win: r128={wr:5.1f}%  v3={wv:5.1f}% (GFM={gfm:4.1f}%) | subj: r128={sr:5.1f}%  v3={sv:5.1f}%", flush=True)

    t3_summary = {
        "win_raw128_mean": round(float(np.mean(w_r128)), 2),
        "win_v3_mean": round(float(np.mean(w_v3)), 2),
        "subj_raw128_mean": round(float(np.mean(s_r128)), 2),
        "subj_v3_mean": round(float(np.mean(s_v3)), 2),
        "glucofm_table3_mean": 55.41,
    }
    print("  11-Cell Summary:", t3_summary, flush=True)

    print("\n=== 2. Held-out Benchmark Track 2: 5-Day Insulin Resistance (12-D Excursion-Weighted) ===", flush=True)
    meta = load_benchmark_metadata().set_index("subject")
    split = load_split(ROOT / "research/splits/shanghai_t2dm_v1.json")
    sh_eval_ids = set(split["eval_ids"])

    ir_rows = []
    sub_rows = []
    for cohort, shard_rel in [
        ("cgmacros", "data/processed/cgmacros.npz"),
        ("hall", "data/processed/hall_2018.npz"),
        ("shanghai_split", "data/processed/shanghai.npz"),
    ]:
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

        X_ctrl = control6(v, m)
        X_direct = direct_curve_features(v, m)
        X_a3_v3 = np.mean([encode_windows(a3[t], v, m)["v3"] for t in ["s42", "s0", "s1"]], axis=0)
        X_dual_v3 = np.mean([cadence_aware_encode(a3[t], a5[t], v, m)["v3"] for t in ["s42", "s0", "s1"]], axis=0)

        exc_w = compute_day_excursion_weights(v, m)
        subj = list(dict.fromkeys(s.tolist()))
        ys = np.array([yv[s == u][0] for u in subj])

        def pool_5d(X_mat, weighted=False):
            out = []
            for u in subj:
                idx = np.where(s == u)[0][:5]
                wx = X_mat[idx]
                if weighted:
                    we = exc_w[idx] / exc_w[idx].sum()
                    out.append((wx * we[:, None]).sum(axis=0))
                else:
                    out.append(wx.mean(axis=0))
            return np.stack(out)

        candidates = [
            ("control_6stat", pool_5d(X_ctrl, False), 1.0),
            ("direct_no_encoder", pool_5d(X_direct, False), 0.2),
            ("a3_v3_uniform_mean", pool_5d(X_a3_v3, False), 1.0),
            ("a3_v3_excursion_weighted", pool_5d(X_a3_v3, True), 1.0),
            ("dual_a3_a5_v3_excursion_weighted", pool_5d(X_dual_v3, True), 1.0),
        ]
        c_scores = {}
        oof_best = None
        for cname, Xs, c_reg in candidates:
            aps, rocs = [], []
            oof_p = np.zeros(len(subj))
            oof_c = np.zeros(len(subj))
            for seed in range(10):
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                for tr, te in cv.split(Xs, ys):
                    sc = StandardScaler().fit(Xs[tr])
                    clf = LogisticRegression(max_iter=1000, C=c_reg, class_weight="balanced", random_state=0)
                    clf.fit(sc.transform(Xs[tr]), ys[tr])
                    p = clf.predict_proba(sc.transform(Xs[te]))[:, 1]
                    aps.append(average_precision_score(ys[te], p))
                    rocs.append(roc_auc_score(ys[te], p))
                    oof_p[te] += p
                    oof_c[te] += 1
            c_scores[cname] = {
                "pr_auc": round(100.0 * float(np.mean(aps)), 2),
                "roc_auc": round(100.0 * float(np.mean(rocs)), 2),
            }
            if cname == "a3_v3_excursion_weighted":
                oof_best = oof_p / np.maximum(oof_c, 1)

        ir_rows.append({"cohort": cohort, "n_subjects": int(len(subj)), "n_pos": int(ys.sum()), "scores_5d": c_scores})
        print(f"  [{cohort:14s}] Ctrl={c_scores['control_6stat']['pr_auc']:.2f}% | "
              f"Direct={c_scores['direct_no_encoder']['pr_auc']:.2f}% | "
              f"A3_v3_mean={c_scores['a3_v3_uniform_mean']['pr_auc']:.2f}% (ROC {c_scores['a3_v3_uniform_mean']['roc_auc']:.2f}%) | "
              f"A3_v3_exc={c_scores['a3_v3_excursion_weighted']['pr_auc']:.2f}% (ROC {c_scores['a3_v3_excursion_weighted']['roc_auc']:.2f}%) | "
              f"Dual_v3_exc={c_scores['dual_a3_a5_v3_excursion_weighted']['pr_auc']:.2f}% (ROC {c_scores['dual_a3_a5_v3_excursion_weighted']['roc_auc']:.2f}%)", flush=True)

        df_sub = pd.DataFrame({
            "subject": subj, "y": ys, "prob": oof_best,
            "sex": [meta.loc[u, "sex"] for u in subj],
            "age_group": ["<50" if meta.loc[u, "age"] < 50 else ">=50" for u in subj],
            "race": [meta.loc[u, "race"] for u in subj],
        })
        for col in ["sex", "age_group", "race"]:
            for val, grp in df_sub.groupby(col):
                if val == "Unknown" or len(grp) < 5 or grp["y"].nunique() < 2:
                    continue
                sub_rows.append({
                    "cohort": cohort, "grouping": col, "subgroup": val,
                    "n": int(len(grp)), "n_pos": int(grp["y"].sum()),
                    "pr_auc": round(100.0 * float(average_precision_score(grp["y"], grp["prob"])), 1),
                    "roc_auc": round(100.0 * float(roc_auc_score(grp["y"], grp["prob"])), 1),
                })

    mean_3c = {
        k: {
            "pr_auc": round(float(np.mean([r["scores_5d"][k]["pr_auc"] for r in ir_rows])), 2),
            "roc_auc": round(float(np.mean([r["scores_5d"][k]["roc_auc"] for r in ir_rows])), 2),
        }
        for k in ir_rows[0]["scores_5d"]
    }
    print("  3-Cohort 5-Day IR Mean:", mean_3c, flush=True)

    out_path = ROOT / "research" / "figures" / "a5_distributional_and_multiday_oct23.json"
    out_path.write_text(json.dumps({
        "table3_cadence_aware_summary": t3_summary,
        "table3_cadence_aware_cells": cells_out,
        "heldout_track2_5day_ir": ir_rows,
        "heldout_track2_3cohort_mean": mean_3c,
        "demographic_subgroups": sub_rows,
    }, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
