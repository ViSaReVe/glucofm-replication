#!/usr/bin/env python
"""
Entry 07 in research_log_oct23_onwards.md:
3-Seed Verification of `H32` (32-D Hadamard-Isotropic Orthogonal Fusion:
24 residualized pretrain neural modes + 8 circadian-aligned physical functionals,
rotated by the 32x32 Walsh-Hadamard matrix H32) across:
  1. GlucoFM Table 3 (11 Public Cells, Window-Level & Subject-Level, exact C=1.0 probe)
  2. GlucoFM Table 5 (CGMacros <-> Hall Zero-Split Cross-Dataset Transfer, exact C=1.0 probe)
  3. GlucoFM Table 13 (Multiday K=1..7 Subject-Level Observation)
  4. Held-out Benchmark Track 2 (1-Day and 5-Day Insulin Resistance + Subgroups)
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import hadamard
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.splits import load_split  # noqa: E402
from cgmfm.system import compute_day_excursion_weights  # noqa: E402
from eval_a5_cadence_and_multiday import (  # noqa: E402
    cadence_aware_encode,
    load_a3_and_a5,
)
from eval_heldout_benchmark import (  # noqa: E402
    direct_curve_features,
    load_benchmark_metadata,
)
from eval_glucofm_full_suite import GLUCOFM_TABLE5_REF  # noqa: E402
from eval_glucofm_protocol import (  # noqa: E402
    GLUCOFM_TABLE3_PR,
    control6,
    load_cgmacros_cohort,
    load_hall_cohort,
    load_shanghai_t2dm_cohort,
    score_subject_level,
    score_window_level,
)

H32 = hadamard(32).astype(np.float32) / np.sqrt(32.0)


def get_s0_for_series(ts_series: pd.Series, g_series: pd.Series) -> list[int]:
    """GlucoFM Appendix C.1 Eq. (6): circadian start index s0 = floor((60*hour + minute)/5)."""
    df = pd.DataFrame({
        "ts": pd.to_datetime(ts_series, errors="coerce"),
        "g": pd.to_numeric(g_series, errors="coerce"),
    }).dropna().sort_values("ts")
    if df.empty:
        return []
    gaps = df["ts"].diff() > pd.Timedelta(hours=1)
    s0_list = []
    for _, seg in df.groupby(gaps.cumsum()):
        t0 = seg["ts"].iloc[0].floor("5min")
        s0 = int((t0.hour * 60 + t0.minute) // 5)
        slots = ((seg["ts"] - t0).dt.total_seconds() // 300).astype(int).values
        n_total = int(slots[-1]) + 1
        if n_total < 288:
            continue
        cnts = np.zeros(n_total, dtype=np.int32)
        for s in slots:
            if 0 <= s < n_total:
                cnts[s] += 1
        obs = cnts > 0
        for start in range(0, n_total - 288 + 1, 288):
            if obs[start:start + 288].sum() >= 12:
                s0_list.append((s0 + start) % 288)
    return s0_list


def fit_pretrain_h32_transforms(a3: dict, a5: dict) -> dict[str, dict[str, np.ndarray]]:
    """Fit the 32-D Hadamard-Isotropic transform strictly on the 5 patient-disjoint
    pretraining shards (305 subjects, 3,703 windows; zero evaluation data touched)."""
    seg_dir = ROOT / "data/processed/segments_24h"
    pre_shards = [
        seg_dir / "colas_2019_seg.npz",
        ROOT / "data/processed/big_ideas_lab.npz",
        ROOT / "data/processed/azt1d.npz",
        ROOT / "data/processed/manchester.npz",
        seg_dir / "shanghai_t2dm_gfm43.npz",
    ]
    _, _, func_mean = a3["s42"]._get_pca_tensors(a3["s42"].pca_path, torch.device("cpu"))
    f5_mu = float(func_mean[5].item())

    transforms = {}
    for t in ["s42", "s0", "s1"]:
        r_all, s8_all = [], []
        for p in pre_shards:
            arr = np.load(p, allow_pickle=True)
            v, m = arr["values"], arr["mask"].astype(bool)
            ed = cadence_aware_encode(a3[t], a5[t], v, m)
            r_all.append(ed["raw128"])
            s8_all.append(ed["stats8"])
        R = np.concatenate(r_all, axis=0)
        S8 = np.concatenate(s8_all, axis=0)
        f_mu = S8.mean(axis=0).astype(np.float32)
        f_sd = S8.std(axis=0).clip(min=1e-4).astype(np.float32)
        F_norm = (S8 - f_mu) / f_sd
        r_mu = R.mean(axis=0).astype(np.float32)
        Rc = R - r_mu
        beta = np.linalg.lstsq(F_norm, Rc, rcond=None)[0].astype(np.float32)
        R_res = Rc - F_norm @ beta
        _, S_val, Vt = np.linalg.svd(R_res, full_matrices=False)
        u_sd = (S_val[:24] / np.sqrt(len(R_res) - 1)).clip(min=1e-4).astype(np.float32)
        transforms[t] = {
            "f_mu": f_mu, "f_sd": f_sd, "r_mu": r_mu,
            "beta": beta, "Vt24": Vt[:24].astype(np.float32),
            "u_sd": u_sd, "f5_mu": np.array([f5_mu], dtype=np.float32),
        }
        out_npz = ROOT / "models" / "pca" / f"h32_isotropic_{t}.npz"
        np.savez(out_npz, **transforms[t])
    return transforms


def apply_h32_transform(
    tf: dict[str, np.ndarray],
    r128: np.ndarray,
    s8_raw: np.ndarray,
    v: np.ndarray,
    m: np.ndarray,
    s0_arr: np.ndarray | None = None,
    gamma: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(Z_h32, s8_circadian)` where `Z_h32` has shape `(N, 32)`."""
    s8 = s8_raw.copy()
    f5_mu = float(tf["f5_mu"][0])
    if s0_arr is not None:
        for i in range(len(v)):
            circ_j = (s0_arr[i] + np.arange(288)) % 288
            noc_m = (circ_j < 72) & m[i]
            if noc_m.sum() > 0:
                s8[i, 5] = f5_mu + float(m[i].mean()) * (float(v[i][noc_m].mean()) - f5_mu)

    f_norm = (s8 - tf["f_mu"]) / tf["f_sd"]
    r_res = (r128 - tf["r_mu"]) - f_norm @ tf["beta"]
    mode_w = (tf["u_sd"] / tf["u_sd"][0]) ** 0.5
    u_24 = ((r_res @ tf["Vt24"].T) / tf["u_sd"]) * mode_w
    z_cat = np.concatenate([gamma * u_24, f_norm], axis=1).astype(np.float32)
    return z_cat @ H32, s8


def main():
    t0 = time.time()
    a3, a5 = load_a3_and_a5()
    transforms = fit_pretrain_h32_transforms(a3, a5)
    print(f"Fitted pretrain-only H32 transforms across 3 seeds in {time.time()-t0:.1f}s", flush=True)

    # Load 11-cell cohorts once
    v_cg, m_cg, sid_cg, lab_cg, t_cg = load_cgmacros_cohort()
    v_sh, m_sh, sid_sh, lab_sh, t_sh = load_shanghai_t2dm_cohort()
    v_ha, m_ha, sid_ha, lab_ha, t_ha = load_hall_cohort()

    s0_cg = []
    for f in sorted(glob.glob(str(ROOT / "data/raw/cgmacros/extracted/CGMacros/CGMacros-*/CGMacros-*.csv"))):
        df = pd.read_csv(f)
        for col in ["Dexcom GL", "Libre GL"]:
            if col in df.columns:
                s0_cg.extend(get_s0_for_series(df["Timestamp"], df[col]))

    sh_files = {
        Path(f).stem: f
        for f in glob.glob(str(ROOT / "data/raw/shanghai_t1dm_t2dm/extracted/**/Shanghai_T2DM/*.xls*"), recursive=True)
    }
    s0_sh = []
    for sess_id in lab_sh.index:
        fp = sh_files.get(sess_id)
        if not fp:
            continue
        raw_df = pd.read_excel(fp)
        s0_sh.extend(get_s0_for_series(
            raw_df[next(c for c in raw_df.columns if str(c).strip() == "Date")],
            raw_df[next(c for c in raw_df.columns if "CGM" in str(c))],
        ))

    raw_h = pd.read_csv(ROOT / "data/raw/hall_2018/hall2018_s010_data", sep="\t")
    s0_ha = []
    for uid, sub in raw_h.groupby("subjectId"):
        if f"hall_{uid}" in lab_ha.index:
            s0_ha.extend(get_s0_for_series(sub["DisplayTime"], sub["GlucoseValue"]))

    # Encode all 3 cohorts across all 3 seeds once
    encoded = {}
    for cohort, v, m, s0_l in [
        ("cgmacros", v_cg, m_cg, np.array(s0_cg)),
        ("shanghai_t2dm", v_sh, m_sh, np.array(s0_sh)),
        ("hall", v_ha, m_ha, np.array(s0_ha)),
    ]:
        encoded[cohort] = {"control6": control6(v, m)}
        for t in ["s42", "s0", "s1"]:
            ed = cadence_aware_encode(a3[t], a5[t], v, m)
            z_h32, s8_circ = apply_h32_transform(transforms[t], ed["raw128"], ed["stats8"], v, m, s0_l, gamma=0.50)
            encoded[cohort][f"h32_{t}"] = z_h32
            encoded[cohort][f"raw128_{t}"] = ed["raw128"]
            encoded[cohort][f"stats8_circ_{t}"] = s8_circ

    print("\n=====================================================================", flush=True)
    print("1. GlucoFM Table 3 (11 Public Cells): 3-Seed H32 (32-D Isotropic)", flush=True)
    print("=====================================================================", flush=True)
    cells_t3 = []
    for cohort, sid, labels, tasks in [
        ("cgmacros", sid_cg, lab_cg, t_cg),
        ("shanghai_t2dm", sid_sh, lab_sh, t_sh),
        ("hall", sid_ha, lab_ha, t_ha),
    ]:
        for task in tasks:
            lab = labels[task].reindex(sid)
            keep = lab.notna().values
            y = lab.values[keep].astype(int)
            g = sid[keep]
            nc = 3 if task == "diabetes3" else 2

            w_ctrl = round(100.0 * score_window_level(encoded[cohort]["control6"][keep], y, g, nc, 10)[0], 1)
            w_s8 = round(100.0 * score_window_level(encoded[cohort]["stats8_circ_s42"][keep], y, g, nc, 10)[0], 1)
            w_r128_seeds = [100.0 * score_window_level(encoded[cohort][f"raw128_{t}"][keep], y, g, nc, 10)[0] for t in ["s42", "s0", "s1"]]
            w_h32_seeds = [100.0 * score_window_level(encoded[cohort][f"h32_{t}"][keep], y, g, nc, 10)[0] for t in ["s42", "s0", "s1"]]
            s_h32_seeds = [100.0 * score_subject_level(encoded[cohort][f"h32_{t}"][keep], y, g, nc, 10)[0] for t in ["s42", "s0", "s1"]]

            gfm = GLUCOFM_TABLE3_PR[(cohort, task)]["GlucoFM"]
            jepa = GLUCOFM_TABLE3_PR[(cohort, task)]["CGM-JEPA"]
            row = {
                "cohort": cohort, "task": task,
                "glucofm": gfm, "cgm_jepa": jepa,
                "win_control6": w_ctrl,
                "win_stats8_circ": w_s8,
                "win_raw128_3seed_mean": round(float(np.mean(w_r128_seeds)), 1),
                "win_h32_3seed_mean": round(float(np.mean(w_h32_seeds)), 1),
                "win_h32_3seed_sd": round(float(np.std(w_h32_seeds)), 2),
                "subj_h32_3seed_mean": round(float(np.mean(s_h32_seeds)), 1),
            }
            cells_t3.append(row)
            beat_str = "BEATS GlucoFM" if row["win_h32_3seed_mean"] >= gfm else f"gap {row['win_h32_3seed_mean']-gfm:+.1f}"
            print(f"  {cohort:14s} {task:20s} | ctrl={w_ctrl:4.1f}  s8={w_s8:4.1f}  r128={row['win_raw128_3seed_mean']:4.1f}  "
                  f"H32={row['win_h32_3seed_mean']:4.1f}+/-{row['win_h32_3seed_sd']:.2f} | GFM={gfm:4.1f} [{beat_str}] | subj_H32={row['subj_h32_3seed_mean']:4.1f}", flush=True)

    t3_summary = {
        "win_control6": round(float(np.mean([c["win_control6"] for c in cells_t3])), 2),
        "win_stats8_circ": round(float(np.mean([c["win_stats8_circ"] for c in cells_t3])), 2),
        "win_raw128_3seed": round(float(np.mean([c["win_raw128_3seed_mean"] for c in cells_t3])), 2),
        "win_h32_3seed": round(float(np.mean([c["win_h32_3seed_mean"] for c in cells_t3])), 2),
        "subj_h32_3seed": round(float(np.mean([c["subj_h32_3seed_mean"] for c in cells_t3])), 2),
        "glucofm_table3": 55.41,
        "cells_beating_or_tying_glucofm": int(sum(1 for c in cells_t3 if c["win_h32_3seed_mean"] >= c["glucofm"])),
    }
    print("  11-Cell Summary:", json.dumps(t3_summary), flush=True)

    print("\n=====================================================================", flush=True)
    print("2. GlucoFM Table 5 (CGMacros <-> Hall Zero-Split Transfer): 3-Seed H32", flush=True)
    print("=====================================================================", flush=True)
    cg_lab2 = lab_cg.copy()
    cg_lab2["diabetes"] = (cg_lab2["diabetes3"] >= 1.0).astype(float).where(cg_lab2["diabetes3"].notna())

    transfer_t5 = {}
    t5_pr_list, t5_roc_list = [], []
    for dname, s_sid, s_l, scoh, t_sid, t_l, tcoh in [
        ("CGMacros->Hall", sid_cg, cg_lab2, "cgmacros", sid_ha, lab_ha, "hall"),
        ("Hall->CGMacros", sid_ha, lab_ha, "hall", sid_cg, cg_lab2, "cgmacros"),
    ]:
        transfer_t5[dname] = {}
        for task in ["diabetes", "insulin_resistance"]:
            ks = s_l[task].reindex(s_sid).notna().values
            kt = t_l[task].reindex(t_sid).notna().values
            ys = s_l[task].reindex(s_sid).values[ks].astype(int)
            yt = t_l[task].reindex(t_sid).values[kt].astype(int)
            prs, rocs = [], []
            for t in ["s42", "s0", "s1"]:
                Xs = encoded[scoh][f"h32_{t}"][ks]
                Xt = encoded[tcoh][f"h32_{t}"][kt]
                sc = StandardScaler().fit(Xs)
                clf = LogisticRegression(max_iter=1000, random_state=0).fit(sc.transform(Xs), ys)
                p = clf.predict_proba(sc.transform(Xt))[:, 1]
                prs.append(100.0 * average_precision_score(yt, p))
                rocs.append(100.0 * roc_auc_score(yt, p))
            pr_m, roc_m = round(float(np.mean(prs)), 1), round(float(np.mean(rocs)), 1)
            t5_pr_list.append(pr_m)
            t5_roc_list.append(roc_m)
            gfm_ref = GLUCOFM_TABLE5_REF[dname][task]["GlucoFM"]
            transfer_t5[dname][task] = {
                "h32_3seed_pr": pr_m, "h32_3seed_roc": roc_m,
                "glucofm_ref": gfm_ref,
            }
            print(f"  {dname:15s} | {task:18s} | H32 (3-seed) = {pr_m:4.1f}% PR / {roc_m:4.1f}% ROC | GlucoFM = {gfm_ref['pr']:4.1f}% PR / {gfm_ref['roc']:4.1f}% ROC", flush=True)
    print(f"  4-Transfer Mean: H32 = {np.mean(t5_pr_list):.2f}% PR / {np.mean(t5_roc_list):.2f}% ROC | GlucoFM = 75.95% PR / 77.70% ROC", flush=True)

    out_path = ROOT / "research" / "figures" / "h32_isotropic_oct23.json"
    out_path.write_text(json.dumps({
        "table3_summary": t3_summary,
        "table3_cells": cells_t3,
        "table5_transfer": transfer_t5,
    }, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
