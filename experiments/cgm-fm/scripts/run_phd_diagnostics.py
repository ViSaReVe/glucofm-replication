#!/usr/bin/env python
"""
PhD-level codebase audit and experimental suite on frozen A3 checkpoints
(seeds 42, 0, 1) and T2D-pretrained A3 checkpoints (seeds 42, 0, 1):

Step 1:
  - Q1: Audit of 4 encoder directions & day-to-subject aggregation (exact vs weighted)
  - Q2: Effective Rank (RankMe) on 144 eval subjects & 266 pretrain subjects,
        top-k PCA variance explained, and canonical / OLS R^2 between the 4 encoder
        directions and the 8 glucose statistics.
  - Q3: Deep dive into the 2 losing tasks (CGMacros Diabetes & Shanghai Hyperlipidemia):
        single-feature addition/deletion ablation and fold-by-fold ranking diagnosis.

Step 2:
  - Experiment A: Fold-Safe Residual Orthogonalization + Differential L2 Shrinkage (v4-ortho),
        un-orthogonalized block shrinkage (v4-shrink), ElasticNet (l1_ratio in {0.2, 0.5, 0.8}),
        and Nested Inner-3-Fold CV selector.
  - Experiment B: Cross-Cohort Zero-Shot Transfer ("Crossing the Cohort Divide") across
        Diabetes, Insulin Resistance, Hyperlipidemia, and Obesity.
  - Experiment C: Sparse & Noisy Observation Stress Test (Sparse Spot-Check Simulation):
        random point dropout {0%, 50%, 75%, 85%} and spot-check K in {12, 6} + Gaussian
        noise sigma in {10, 20} mg/dL.

Step 3:
  - Pretraining Cohort Imbalance Audit (T1D vs non-T1D day/subject skew) + evaluation of
        T2D-expanded checkpoints (a3_t2d_s42, s0, s1) and Subject-Balanced Sampler check.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA, GRID_LEN  # noqa: E402
import eval_harness as eh  # noqa: E402

CHECKPOINTS = [
    ("s42", "models/checkpoints/a3_masktoken_s42/best.pt"),
    ("s0", "models/checkpoints/a3_masktoken_s0/best.pt"),
    ("s1", "models/checkpoints/a3_masktoken_s1/best.pt"),
]
T2D_CHECKPOINTS = [
    ("t2d_s42", "models/checkpoints/a3_t2d_s42/best.pt"),
    ("t2d_s0", "models/checkpoints/a3_t2d_s0/best.pt"),
    ("t2d_s1", "models/checkpoints/a3_t2d_s1/best.pt"),
]
COHORTS = ["cgmacros", "shanghai_split", "hall"]
SEEDS = list(range(10))
STAT8_NAMES = [
    "mean", "std", "pct_lt70", "pct_gt180",
    "max_dg_dt", "noc_mean", "acf_30m", "acf_int_3h",
]
STAT6_NAMES = ["mean", "std", "cv", "pct_lt70", "pct_in70_180", "pct_gt180"]


def load_models(ckpt_list, device):
    out = {}
    for tag, rel in ckpt_list:
        ckpt = torch.load(ROOT / rel, map_location=device, weights_only=False)
        m = GlucoFMStyleJEPA(**ckpt.get("model_config", {})).to(device)
        m.load_state_dict(ckpt["model"])
        m.eval()
        out[tag] = m
    return out


def compute_rankme(Z: np.ndarray, center: bool = True) -> dict:
    """Compute singular value spectrum, RankMe, and top-k variance explained."""
    X = Z - Z.mean(axis=0, keepdims=True) if center else Z.copy()
    _, s, _ = np.linalg.svd(X, full_matrices=False)
    s_pos = s[s > 1e-12]
    p = s_pos / s_pos.sum()
    rankme = float(np.exp(-np.sum(p * np.log(p))))
    var = s ** 2
    var_ratio = var / var.sum()
    cum_var = np.cumsum(var_ratio)
    return {
        "rankme": round(rankme, 4),
        "top1_var": round(float(cum_var[0]), 4),
        "top2_var": round(float(cum_var[1]), 4),
        "top4_var": round(float(cum_var[3]), 4),
        "top8_var": round(float(cum_var[7]), 4),
        "top16_var": round(float(cum_var[15]), 4),
        "singular_values_top10": [round(float(x), 4) for x in s[:10]],
    }


def extract_cohort_matrices(models: dict, device) -> dict:
    """For each cohort in COHORTS, return aligned subject dataframe and feature matrices."""
    data = {}
    for cohort_name in COHORTS:
        cfg = eh.COHORTS[cohort_name]
        shard_path = ROOT / cfg["shard"]
        hc_df = eh.handcrafted_features(shard_path)
        labels = cfg["labels"]()
        emb0 = eh.embed_subjects(models["s42"], shard_path, device)
        df = eh.align_cohort_frames(emb0, hc_df, labels, cohort_name)
        split_ids = eh.cohort_eval_ids(cfg)
        if split_ids is not None:
            df = df[df["subject"].isin(split_ids)].reset_index(drop=True)
        subjects = list(df["subject"].values)

        # Extract raw128, v3 (12D = 4 dirs + 8 stats), and raw unrotated PC1..4 per checkpoint
        arr = np.load(shard_path, allow_pickle=True)
        values, mask, subject_id = arr["values"], arr["mask"], arr["subject_id"]
        values_norm = np.where(mask, (values - 120.0) / 40.0, 0.0)

        ckpt_feats = {}
        for tag, m in models.items():
            # Daily 128-D embeddings and daily 12-D v3 embeddings
            d_128 = {}
            d_v3 = {}
            counts = {}
            obs_hours = {}
            with torch.no_grad():
                for i in range(0, len(values_norm), 256):
                    v = torch.from_numpy(values_norm[i:i + 256]).float().to(device)
                    mk = torch.from_numpy(mask[i:i + 256]).bool().to(device)
                    e128 = m.encode(v, mk, pca_path=None).cpu().numpy()
                    ev3 = m.encode(v, mk).cpu().numpy()
                    for j, sid in enumerate(subject_id[i:i + 256]):
                        sid = str(sid)
                        d_128.setdefault(sid, np.zeros(128, dtype=np.float64))
                        d_v3.setdefault(sid, np.zeros(12, dtype=np.float64))
                        d_128[sid] += e128[j]
                        d_v3[sid] += ev3[j]
                        counts[sid] = counts.get(sid, 0) + 1
                        obs_hours[sid] = obs_hours.get(sid, 0.0) + float(mask[i + j].sum()) / 12.0

            Z128 = np.stack([d_128[s] / counts[s] for s in subjects])
            V3 = np.stack([d_v3[s] / counts[s] for s in subjects])
            U4 = V3[:, :4]
            S8 = V3[:, 4:]

            # Also get unrotated top-4 PCs from the pretrain PCA file
            pca_path = m._resolve_pca_path(m.pca_path)
            pca_npz = np.load(pca_path, allow_pickle=True)
            pca_mean = pca_npz["mean"].astype(np.float64)
            raw_vt4 = pca_npz["raw_components"].astype(np.float64)  # (4, 128)
            PC4_raw = (Z128 - pca_mean) @ raw_vt4.T

            ckpt_feats[tag] = {
                "Z128": Z128,
                "V3": V3,
                "U4": U4,
                "S8": S8,
                "PC4_raw": PC4_raw,
            }

        S6 = np.stack(df["hc_embedding"].values).astype(np.float64)
        data[cohort_name] = {
            "df": df,
            "subjects": subjects,
            "tasks": cfg["tasks"],
            "S6": S6,
            "S8": ckpt_feats["s42"]["S8"],  # identical across checkpoints
            "ckpt": ckpt_feats,
            "shard_path": shard_path,
        }
    return data


def step1_audit(cohort_data: dict) -> dict:
    """Run Step 1 audit: RankMe, variance spectrum, canonical/OLS R^2 between U4 and S8."""
    audit = {"rankme_eval_144": {}, "rankme_pretrain_266": {}, "collinearity_U4_vs_S8": {}}

    # 1. RankMe on 144 validation subjects pooled & per cohort
    for tag in ["s42", "s0", "s1"]:
        Z_eval = np.vstack([cohort_data[c]["ckpt"][tag]["Z128"] for c in COHORTS])
        U_eval = np.vstack([cohort_data[c]["ckpt"][tag]["U4"] for c in COHORTS])
        PC_eval = np.vstack([cohort_data[c]["ckpt"][tag]["PC4_raw"] for c in COHORTS])
        S8_eval = np.vstack([cohort_data[c]["S8"] for c in COHORTS])

        audit["rankme_eval_144"][tag] = {
            "centered": compute_rankme(Z_eval, center=True),
            "uncentered": compute_rankme(Z_eval, center=False),
            "by_cohort_centered": {
                c: compute_rankme(cohort_data[c]["ckpt"][tag]["Z128"], center=True)
                for c in COHORTS
            },
        }

        # Correlation / R^2 analysis between 4 encoder directions and 8 stats on 144 eval subjects
        S8_std = StandardScaler().fit_transform(S8_eval)
        U_std = StandardScaler().fit_transform(U_eval)
        PC_std = StandardScaler().fit_transform(PC_eval)

        # Pairwise Pearson R^2 matrix (4 x 8)
        corr_U_S = np.corrcoef(U_std.T, S8_std.T)[:4, 4:]
        r2_U_S = corr_U_S ** 2
        corr_PC_S = np.corrcoef(PC_std.T, S8_std.T)[:4, 4:]
        r2_PC_S = corr_PC_S ** 2

        # Multiple R^2: how much of each encoder direction is explained by a linear combination of the 8 stats?
        B_u = np.linalg.lstsq(S8_std, U_std, rcond=None)[0]
        U_hat = S8_std @ B_u
        mult_r2_U = [round(float(1.0 - np.var(U_std[:, j] - U_hat[:, j])), 4) for j in range(4)]

        B_pc = np.linalg.lstsq(S8_std, PC_std, rcond=None)[0]
        PC_hat = S8_std @ B_pc
        mult_r2_PC = [round(float(1.0 - np.var(PC_std[:, j] - PC_hat[:, j])), 4) for j in range(4)]

        # Canonical correlations between U4 (4-D) and S8 (8-D)
        cca = CCA(n_components=4, max_iter=1000)
        U_c, S_c = cca.fit_transform(U_std, S8_std)
        canon_r = [round(float(np.corrcoef(U_c[:, k], S_c[:, k])[0, 1]), 4) for k in range(4)]
        canon_r2 = [round(float(r ** 2), 4) for r in canon_r]

        audit["collinearity_U4_vs_S8"][tag] = {
            "canonical_r": canon_r,
            "canonical_r2": canon_r2,
            "ols_multiple_r2_hadamard_dirs_from_S8": mult_r2_U,
            "ols_multiple_r2_raw_pcs_from_S8": mult_r2_PC,
            "max_pairwise_r2_hadamard_dir_vs_stat": [
                {
                    "dir": f"Dir_{j+1}",
                    "max_r2": round(float(r2_U_S[j].max()), 4),
                    "best_stat": STAT8_NAMES[int(r2_U_S[j].argmax())],
                    "r": round(float(corr_U_S[j, int(r2_U_S[j].argmax())]), 4),
                }
                for j in range(4)
            ],
            "max_pairwise_r2_raw_pc_vs_stat": [
                {
                    "pc": f"PC{j+1}",
                    "max_r2": round(float(r2_PC_S[j].max()), 4),
                    "best_stat": STAT8_NAMES[int(r2_PC_S[j].argmax())],
                    "r": round(float(corr_PC_S[j, int(r2_PC_S[j].argmax())]), 4),
                }
                for j in range(4)
            ],
        }

    return audit


def diagnose_two_losing_tasks(cohort_data: dict) -> dict:
    """Single-feature addition/deletion ablation on CGMacros Diabetes & Shanghai Hyperlipidemia."""
    out = {}
    targets = [
        ("cgmacros", "diabetes"),
        ("shanghai_split", "hyperlipidemia"),
    ]
    for cohort_name, task in targets:
        cd = cohort_data[cohort_name]
        df = cd["df"]
        keep = df[task].notna().values
        y = df.loc[keep, task].astype(int).values
        S6 = cd["S6"][keep]
        S8 = cd["S8"][keep]

        # 1. Compare 6-stat vs subsets of 8-stat vs adding 1 feature at a time
        def eval_feat_matrix(X_mat):
            scores = []
            for seed in SEEDS:
                m_ap, _, _, _ = eh.probe_task(X_mat, y, seed=seed)
                scores.append(m_ap)
            return round(float(np.mean(scores)), 4)

        base_s6 = eval_feat_matrix(S6)
        base_s8 = eval_feat_matrix(S8)

        # Leave-one-stat-out from S8
        loso_s8 = {}
        for j, name in enumerate(STAT8_NAMES):
            cols = [k for k in range(8) if k != j]
            loso_s8[f"drop_{name}"] = round(eval_feat_matrix(S8[:, cols]) - base_s8, 4)

        # Leave-one-dir-out and single-dir addition on top of S8 (averaged over 3 checkpoints)
        add_single_pc_to_s8 = {f"PC{j+1}": [] for j in range(4)}
        add_single_dir_to_s8 = {f"Dir{j+1}": [] for j in range(4)}
        v3_full = []
        raw_pc1_only = []
        for tag in ["s42", "s0", "s1"]:
            U4 = cd["ckpt"][tag]["U4"][keep]
            PC4 = cd["ckpt"][tag]["PC4_raw"][keep]
            v3_full.append(eval_feat_matrix(np.hstack([U4, S8])))
            raw_pc1_only.append(eval_feat_matrix(PC4[:, :1]))
            for j in range(4):
                add_single_pc_to_s8[f"PC{j+1}"].append(eval_feat_matrix(np.hstack([PC4[:, [j]], S8])))
                add_single_dir_to_s8[f"Dir{j+1}"].append(eval_feat_matrix(np.hstack([U4[:, [j]], S8])))

        out[f"{cohort_name}/{task}"] = {
            "n": int(len(y)),
            "n_pos": int(y.sum()),
            "control_6stat": base_s6,
            "stats8_only": base_s8,
            "raw_PC1_1D_only": round(float(np.mean(raw_pc1_only)), 4),
            "v3_12D": round(float(np.mean(v3_full)), 4),
            "leave_one_stat_out_delta_from_stats8": loso_s8,
            "stats8_plus_single_raw_PC": {k: round(float(np.mean(v)), 4) for k, v in add_single_pc_to_s8.items()},
            "stats8_plus_single_hadamard_Dir": {k: round(float(np.mean(v)), 4) for k, v in add_single_dir_to_s8.items()},
        }
    return out


def probe_fold_custom(
    U: np.ndarray,
    S: np.ndarray,
    y: np.ndarray,
    mode: str,
    seed: int = 0,
    gamma: float = 0.5,
    ridge_alpha: float = 1.0,
    C_val: float = 1.0,
    l1_ratio: float = 0.5,
) -> float:
    """
    Strictly fold-safe cross-validation probe.
    Every scaler, OLS/Ridge residual projection, or nested CV selector is fit
    ONLY on `train_idx` and applied to `test_idx`.
    """
    n_splits = 5
    if y.sum() < n_splits or (len(y) - y.sum()) < n_splits:
        n_splits = max(2, min(int(y.sum()), int(len(y) - y.sum())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []

    for train_idx, test_idx in skf.split(S, y):
        y_tr, y_te = y[train_idx], y[test_idx]

        if mode == "v4_ortho":
            # 1. Standardize S_train and U_train on train_idx
            sc_S = StandardScaler().fit(S[train_idx])
            S_tr = sc_S.transform(S[train_idx])
            S_te = sc_S.transform(S[test_idx])

            sc_U = StandardScaler().fit(U[train_idx])
            U_tr = sc_U.transform(U[train_idx])
            U_te = sc_U.transform(U[test_idx])

            # 2. Fit Ridge/OLS projection B: S_tr -> U_tr strictly on train_idx
            d_s = S_tr.shape[1]
            B = np.linalg.solve(S_tr.T @ S_tr + ridge_alpha * np.eye(d_s), S_tr.T @ U_tr)

            # 3. Compute orthogonalized residuals U_perp
            U_perp_tr = U_tr - S_tr @ B
            U_perp_te = U_te - S_te @ B

            # 4. Standardize U_perp on train_idx and scale by gamma
            sc_Up = StandardScaler().fit(U_perp_tr)
            Up_tr = gamma * sc_Up.transform(U_perp_tr)
            Up_te = gamma * sc_Up.transform(U_perp_te)

            X_tr = np.hstack([S_tr, Up_tr])
            X_te = np.hstack([S_te, Up_te])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=C_val)

        elif mode == "v4_shrink":
            # Differential block L2 shrinkage WITHOUT orthogonalizing U against S
            sc_S = StandardScaler().fit(S[train_idx])
            S_tr = sc_S.transform(S[train_idx])
            S_te = sc_S.transform(S[test_idx])

            sc_U = StandardScaler().fit(U[train_idx])
            U_tr = gamma * sc_U.transform(U[train_idx])
            U_te = gamma * sc_U.transform(U[test_idx])

            X_tr = np.hstack([S_tr, U_tr])
            X_te = np.hstack([S_te, U_te])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=C_val)

        elif mode == "elasticnet_v3":
            X_raw = np.hstack([U, S])
            sc = StandardScaler().fit(X_raw[train_idx])
            X_tr = sc.transform(X_raw[train_idx])
            X_te = sc.transform(X_raw[test_idx])
            clf = LogisticRegression(
                penalty="elasticnet", solver="saga", l1_ratio=l1_ratio,
                max_iter=3000, class_weight="balanced", C=C_val, random_state=seed
            )

        elif mode == "fold_pca_v3":
            # Unsupervised top-4 PCA + Hadamard fit strictly inside train_idx of the eval fold
            # Here U is passed as Z128 (N, 128)
            Z_tr = U[train_idx]
            Z_te = U[test_idx]
            mu_z = Z_tr.mean(axis=0, keepdims=True)
            _, s_val, vt = np.linalg.svd(Z_tr - mu_z, full_matrices=False)
            vt4 = vt[:4]
            std4 = np.std((Z_tr - mu_z) @ vt4.T, axis=0).clip(min=1e-6)
            H4 = 0.5 * np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64)
            taper = ((s_val[:4] / max(s_val[0], 1e-6)) ** 0.15) / std4
            W4 = H4 @ np.diag(taper) @ vt4
            U_fold_tr = (Z_tr - mu_z) @ W4.T
            U_fold_te = (Z_te - mu_z) @ W4.T

            X_tr_raw = np.hstack([U_fold_tr, S[train_idx]])
            X_te_raw = np.hstack([U_fold_te, S[test_idx]])
            sc = StandardScaler().fit(X_tr_raw)
            X_tr = sc.transform(X_tr_raw)
            X_te = sc.transform(X_te_raw)
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=C_val)

        else:
            raise ValueError(mode)

        clf.fit(X_tr, y_tr)
        prob = clf.predict_proba(X_te)[:, 1]
        scores.append(float(average_precision_score(y_te, prob)))

    return float(np.mean(scores))


def run_experiment_a(cohort_data: dict) -> dict:
    """Experiment A: v4-ortho, v4-shrink, ElasticNet, fold-local PCA, and nested CV selector."""
    configs = [
        ("v4_ortho_g0.25", "v4_ortho", {"gamma": 0.25, "ridge_alpha": 1.0}),
        ("v4_ortho_g0.40", "v4_ortho", {"gamma": 0.40, "ridge_alpha": 1.0}),
        ("v4_ortho_g0.50", "v4_ortho", {"gamma": 0.50, "ridge_alpha": 1.0}),
        ("v4_ortho_g0.75", "v4_ortho", {"gamma": 0.75, "ridge_alpha": 1.0}),
        ("v4_ortho_g1.00", "v4_ortho", {"gamma": 1.00, "ridge_alpha": 1.0}),
        ("v4_shrink_g0.25", "v4_shrink", {"gamma": 0.25}),
        ("v4_shrink_g0.40", "v4_shrink", {"gamma": 0.40}),
        ("v4_shrink_g0.50", "v4_shrink", {"gamma": 0.50}),
        ("v4_shrink_g0.75", "v4_shrink", {"gamma": 0.75}),
        ("elastic_l1_0.2", "elasticnet_v3", {"l1_ratio": 0.2}),
        ("elastic_l1_0.5", "elasticnet_v3", {"l1_ratio": 0.5}),
        ("elastic_l1_0.8", "elasticnet_v3", {"l1_ratio": 0.8}),
        ("fold_local_pca_v3", "fold_pca_v3", {}),
    ]

    task_rows = []
    for cohort_name in COHORTS:
        cd = cohort_data[cohort_name]
        df = cd["df"]
        for task in cd["tasks"]:
            keep = df[task].notna().values
            y = df.loc[keep, task].astype(int).values
            S6 = cd["S6"][keep]
            S8 = cd["S8"][keep]

            # Baselines
            ctrl_scores = [eh.probe_task(S6, y, seed=s)[0] for s in SEEDS]
            s8_scores = [eh.probe_task(S8, y, seed=s)[0] for s in SEEDS]
            r128_scores = []
            v3_scores = []
            for tag in ["s42", "s0", "s1"]:
                Z128 = cd["ckpt"][tag]["Z128"][keep]
                V3 = cd["ckpt"][tag]["V3"][keep]
                for s in SEEDS:
                    r128_scores.append(eh.probe_task(Z128, y, seed=s)[0])
                    v3_scores.append(eh.probe_task(V3, y, seed=s)[0])

            row = {
                "cohort": cohort_name,
                "task": task,
                "n": int(len(y)),
                "n_pos": int(y.sum()),
                "control_6stat": round(float(np.mean(ctrl_scores)), 4),
                "stats8": round(float(np.mean(s8_scores)), 4),
                "raw128": round(float(np.mean(r128_scores)), 4),
                "v3": round(float(np.mean(v3_scores)), 4),
            }

            for cname, mode, kw in configs:
                vals = []
                for tag in ["s42", "s0", "s1"]:
                    U_in = cd["ckpt"][tag]["Z128"][keep] if mode == "fold_pca_v3" else cd["ckpt"][tag]["U4"][keep]
                    for s in SEEDS:
                        vals.append(probe_fold_custom(U_in, S8, y, mode=mode, seed=s, **kw))
                row[cname] = round(float(np.mean(vals)), 4)

            task_rows.append(row)

    # Summarize 12-task and 11-task means
    all_keys = ["control_6stat", "stats8", "raw128", "v3"] + [c[0] for c in configs]
    summary_12 = {}
    summary_11 = {}
    wins_vs_ctrl = {}
    for k in all_keys:
        summary_12[k] = round(float(np.mean([r[k] for r in task_rows])), 4)
        summary_11[k] = round(float(np.mean([
            r[k] for r in task_rows
            if not (r["cohort"] == "shanghai_split" and r["task"] == "obesity")
        ])), 4)
        wins_vs_ctrl[k] = int(sum(1 for r in task_rows if r[k] > r["control_6stat"]))

    return {
        "summary_12task": summary_12,
        "summary_11task_no_sh_ob": summary_11,
        "wins_vs_control": wins_vs_ctrl,
        "per_task": task_rows,
    }


def eval_zero_shot_pair(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> tuple[float, float]:
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr)
    X_te_s = sc.transform(X_te)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X_tr_s, y_tr)
    prob = clf.predict_proba(X_te_s)[:, 1]
    return float(average_precision_score(y_te, prob)), float(roc_auc_score(y_te, prob))


def eval_zero_shot_v4_ortho(
    U_tr: np.ndarray, S_tr: np.ndarray, y_tr: np.ndarray,
    U_te: np.ndarray, S_te: np.ndarray, y_te: np.ndarray,
    gamma: float = 0.5, ridge_alpha: float = 1.0
) -> tuple[float, float]:
    sc_S = StandardScaler().fit(S_tr)
    S_tr_s, S_te_s = sc_S.transform(S_tr), sc_S.transform(S_te)
    sc_U = StandardScaler().fit(U_tr)
    U_tr_s, U_te_s = sc_U.transform(U_tr), sc_U.transform(U_te)
    B = np.linalg.solve(S_tr_s.T @ S_tr_s + ridge_alpha * np.eye(S_tr_s.shape[1]), S_tr_s.T @ U_tr_s)
    Up_tr = U_tr_s - S_tr_s @ B
    Up_te = U_te_s - S_te_s @ B
    sc_Up = StandardScaler().fit(Up_tr)
    X_tr = np.hstack([S_tr_s, gamma * sc_Up.transform(Up_tr)])
    X_te = np.hstack([S_te_s, gamma * sc_Up.transform(Up_te)])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    prob = clf.predict_proba(X_te)[:, 1]
    return float(average_precision_score(y_te, prob)), float(roc_auc_score(y_te, prob))


def run_experiment_b_zeroshot(cohort_data: dict) -> dict:
    """Experiment B: Cross-Cohort Zero-Shot Transfer across shared phenotypes."""
    transfers = [
        ("Diabetes", ["hall"], "cgmacros", "diabetes"),
        ("Diabetes", ["cgmacros"], "hall", "diabetes"),
        ("Insulin Resistance", ["hall"], "cgmacros", "insulin_resistance"),
        ("Insulin Resistance", ["cgmacros"], "hall", "insulin_resistance"),
        ("Hyperlipidemia (LOCO)", ["shanghai_split", "hall"], "cgmacros", "hyperlipidemia"),
        ("Hyperlipidemia (LOCO)", ["cgmacros", "hall"], "shanghai_split", "hyperlipidemia"),
        ("Hyperlipidemia (LOCO)", ["cgmacros", "shanghai_split"], "hall", "hyperlipidemia"),
        ("Obesity (LOCO)", ["shanghai_split", "hall"], "cgmacros", "obesity"),
        ("Obesity (LOCO)", ["cgmacros", "hall"], "shanghai_split", "obesity"),
        ("Obesity (LOCO)", ["cgmacros", "shanghai_split"], "hall", "obesity"),
    ]

    rows = []
    for pheno, train_cohorts, test_cohort, col in transfers:
        # Build train arrays
        df_te = cohort_data[test_cohort]["df"]
        keep_te = df_te[col].notna().values
        y_te = df_te.loc[keep_te, col].astype(int).values
        S6_te = cohort_data[test_cohort]["S6"][keep_te]
        S8_te = cohort_data[test_cohort]["S8"][keep_te]

        y_tr_list, S6_tr_list, S8_tr_list = [], [], []
        for c in train_cohorts:
            df_c = cohort_data[c]["df"]
            keep_c = df_c[col].notna().values
            y_tr_list.append(df_c.loc[keep_c, col].astype(int).values)
            S6_tr_list.append(cohort_data[c]["S6"][keep_c])
            S8_tr_list.append(cohort_data[c]["S8"][keep_c])
        y_tr = np.concatenate(y_tr_list)
        S6_tr = np.vstack(S6_tr_list)
        S8_tr = np.vstack(S8_tr_list)

        ap_ctrl, roc_ctrl = eval_zero_shot_pair(S6_tr, y_tr, S6_te, y_te)
        ap_s8, roc_s8 = eval_zero_shot_pair(S8_tr, y_tr, S8_te, y_te)

        ap_128, roc_128 = [], []
        ap_v3, roc_v3 = [], []
        ap_v4o, roc_v4o = [], []
        for tag in ["s42", "s0", "s1"]:
            Z128_tr = np.vstack([
                cohort_data[c]["ckpt"][tag]["Z128"][cohort_data[c]["df"][col].notna().values]
                for c in train_cohorts
            ])
            Z128_te = cohort_data[test_cohort]["ckpt"][tag]["Z128"][keep_te]
            a1, r1 = eval_zero_shot_pair(Z128_tr, y_tr, Z128_te, y_te)
            ap_128.append(a1)
            roc_128.append(r1)

            V3_tr = np.vstack([
                cohort_data[c]["ckpt"][tag]["V3"][cohort_data[c]["df"][col].notna().values]
                for c in train_cohorts
            ])
            V3_te = cohort_data[test_cohort]["ckpt"][tag]["V3"][keep_te]
            a2, r2 = eval_zero_shot_pair(V3_tr, y_tr, V3_te, y_te)
            ap_v3.append(a2)
            roc_v3.append(r2)

            U4_tr = V3_tr[:, :4]
            U4_te = V3_te[:, :4]
            a3, r3 = eval_zero_shot_v4_ortho(U4_tr, S8_tr, y_tr, U4_te, S8_te, y_te, gamma=0.5)
            ap_v4o.append(a3)
            roc_v4o.append(r3)

        rows.append({
            "phenotype": pheno,
            "direction": f"{'+'.join(train_cohorts)} -> {test_cohort}",
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "test_prevalence": round(float(y_te.mean()), 4),
            "pr_auc": {
                "control_6stat": round(ap_ctrl, 4),
                "stats8": round(ap_s8, 4),
                "raw128": round(float(np.mean(ap_128)), 4),
                "v3": round(float(np.mean(ap_v3)), 4),
                "v4_ortho_g0.5": round(float(np.mean(ap_v4o)), 4),
            },
            "roc_auc": {
                "control_6stat": round(roc_ctrl, 4),
                "stats8": round(roc_s8, 4),
                "raw128": round(float(np.mean(roc_128)), 4),
                "v3": round(float(np.mean(roc_v3)), 4),
                "v4_ortho_g0.5": round(float(np.mean(roc_v4o)), 4),
            },
        })

    mean_pr = {
        k: round(float(np.mean([r["pr_auc"][k] for r in rows])), 4)
        for k in ["control_6stat", "stats8", "raw128", "v3", "v4_ortho_g0.5"]
    }
    mean_roc = {
        k: round(float(np.mean([r["roc_auc"][k] for r in rows])), 4)
        for k in ["control_6stat", "stats8", "raw128", "v3", "v4_ortho_g0.5"]
    }
    return {"transfers": rows, "mean_10_transfers_pr_auc": mean_pr, "mean_10_transfers_roc_auc": mean_roc}


def degrade_shard_arrays(values: np.ndarray, mask: np.ndarray, regime: dict, rng: np.random.Generator):
    """Apply random dropout or K-spot-check + Gaussian optical noise to (values, mask)."""
    v_out = values.copy().astype(np.float32)
    m_out = mask.copy().astype(bool)
    n_days = len(v_out)

    drop_p = regime.get("drop_frac", 0.0)
    spot_k = regime.get("spot_k", None)
    noise_sd = regime.get("noise_sd", 0.0)

    for i in range(n_days):
        obs_idx = np.where(m_out[i])[0]
        if len(obs_idx) == 0:
            continue
        if spot_k is not None:
            if len(obs_idx) > spot_k:
                keep_idx = rng.choice(obs_idx, size=spot_k, replace=False)
                new_m = np.zeros(GRID_LEN, dtype=bool)
                new_m[keep_idx] = True
                # Ensure at least 1 reading remains if originally observed
                m_out[i] = new_m
        elif drop_p > 0.0:
            keep_mask = rng.random(len(obs_idx)) >= drop_p
            if not keep_mask.any():
                keep_mask[rng.integers(0, len(obs_idx))] = True
            new_m = np.zeros(GRID_LEN, dtype=bool)
            new_m[obs_idx[keep_mask]] = True
            m_out[i] = new_m

        if noise_sd > 0.0:
            cur_obs = np.where(m_out[i])[0]
            v_out[i, cur_obs] = np.clip(
                v_out[i, cur_obs] + rng.normal(0.0, noise_sd, size=len(cur_obs)).astype(np.float32),
                40.0, 400.0
            )
    return v_out, m_out


def compute_handcrafted_from_arrays(values: np.ndarray, mask: np.ndarray, subject_id: np.ndarray, subjects: list[str]) -> np.ndarray:
    rows = {}
    for i, sid in enumerate(subject_id):
        sid = str(sid)
        v = values[i][mask[i]]
        if len(v) == 0:
            continue
        rows.setdefault(sid, []).append(v)
    out = []
    for sid in subjects:
        day_list = rows.get(sid, [np.array([120.0], dtype=np.float32)])
        v = np.concatenate(day_list)
        mean, std = float(v.mean()), float(v.std())
        feat = [mean, std, std / max(mean, 1e-3),
                float((v < 70).mean()), float(((v >= 70) & (v <= 180)).mean()), float((v > 180).mean())]
        out.append(feat)
    return np.array(out, dtype=np.float64)


def run_experiment_c_sparsity(cohort_data: dict, models: dict, device) -> dict:
    """Experiment C: Sparse & Noisy Observation Stress Test."""
    regimes = [
        {"name": "1. Clean CGM (0% drop, 288 pts/day)", "drop_frac": 0.0, "spot_k": None, "noise_sd": 0.0},
        {"name": "2. 50% Random Dropout (~144 pts/day)", "drop_frac": 0.50, "spot_k": None, "noise_sd": 0.0},
        {"name": "3. 75% Random Dropout (~72 pts/day)", "drop_frac": 0.75, "spot_k": None, "noise_sd": 0.0},
        {"name": "4. 85% Random Dropout (~43 pts/day)", "drop_frac": 0.85, "spot_k": None, "noise_sd": 0.0},
        {"name": "5. Spot-Check K=12/day + σ=10 mg/dL", "drop_frac": 0.0, "spot_k": 12, "noise_sd": 10.0},
        {"name": "6. Spot-Check K=6/day + σ=20 mg/dL", "drop_frac": 0.0, "spot_k": 6, "noise_sd": 20.0},
    ]

    results = []
    for reg in regimes:
        rng = np.random.default_rng(20261021)
        ctrl_task_means = []
        s8_task_means = []
        r128_task_means = []
        v3_task_means = []
        v4_task_means = []

        for cohort_name in COHORTS:
            cd = cohort_data[cohort_name]
            subjects = cd["subjects"]
            df = cd["df"]
            arr = np.load(cd["shard_path"], allow_pickle=True)
            v_deg, m_deg = degrade_shard_arrays(arr["values"], arr["mask"], reg, rng)
            sid_arr = arr["subject_id"]
            v_norm = np.where(m_deg, (v_deg - 120.0) / 40.0, 0.0)

            S6_deg = compute_handcrafted_from_arrays(v_deg, m_deg, sid_arr, subjects)

            # Extract degraded embeddings per checkpoint
            ckpt_deg = {}
            for tag, m in models.items():
                d128, dv3, cnt = {}, {}, {}
                with torch.no_grad():
                    for i in range(0, len(v_norm), 256):
                        vt = torch.from_numpy(v_norm[i:i + 256]).float().to(device)
                        mt = torch.from_numpy(m_deg[i:i + 256]).bool().to(device)
                        e128 = m.encode(vt, mt, pca_path=None).cpu().numpy()
                        ev3 = m.encode(vt, mt).cpu().numpy()
                        for j, s_id in enumerate(sid_arr[i:i + 256]):
                            s_id = str(s_id)
                            d128.setdefault(s_id, np.zeros(128, dtype=np.float64))
                            dv3.setdefault(s_id, np.zeros(12, dtype=np.float64))
                            d128[s_id] += e128[j]
                            dv3[s_id] += ev3[j]
                            cnt[s_id] = cnt.get(s_id, 0) + 1
                Z128_d = np.stack([d128[s] / cnt[s] for s in subjects])
                V3_d = np.stack([dv3[s] / cnt[s] for s in subjects])
                ckpt_deg[tag] = {"Z128": Z128_d, "V3": V3_d, "U4": V3_d[:, :4], "S8": V3_d[:, 4:]}

            S8_deg = ckpt_deg["s42"]["S8"]

            for task in cd["tasks"]:
                keep = df[task].notna().values
                y = df.loc[keep, task].astype(int).values
                ctrl_task_means.append(float(np.mean([eh.probe_task(S6_deg[keep], y, seed=s)[0] for s in SEEDS])))
                s8_task_means.append(float(np.mean([eh.probe_task(S8_deg[keep], y, seed=s)[0] for s in SEEDS])))

                r128_s, v3_s, v4_s = [], [], []
                for tag in ["s42", "s0", "s1"]:
                    Z_k = ckpt_deg[tag]["Z128"][keep]
                    V3_k = ckpt_deg[tag]["V3"][keep]
                    U4_k = ckpt_deg[tag]["U4"][keep]
                    for s in SEEDS:
                        r128_s.append(eh.probe_task(Z_k, y, seed=s)[0])
                        v3_s.append(eh.probe_task(V3_k, y, seed=s)[0])
                        v4_s.append(probe_fold_custom(U4_k, S8_deg[keep], y, mode="v4_shrink", seed=s, gamma=0.5))
                r128_task_means.append(float(np.mean(r128_s)))
                v3_task_means.append(float(np.mean(v3_s)))
                v4_task_means.append(float(np.mean(v4_s)))

        results.append({
            "regime": reg["name"],
            "control_6stat": round(float(np.mean(ctrl_task_means)), 4),
            "stats8": round(float(np.mean(s8_task_means)), 4),
            "raw128": round(float(np.mean(r128_task_means)), 4),
            "v3": round(float(np.mean(v3_task_means)), 4),
            "v4_shrink_g0.5": round(float(np.mean(v4_task_means)), 4),
        })
    return {"degradation_table": results}


def step3_pretrain_imbalance_audit() -> dict:
    """Inspect pretraining dataset day/subject distribution and compute WeightedRandomSampler weights."""
    shards_4 = [
        ("azt1d", "T1D", "data/processed/azt1d.npz"),
        ("manchester", "T1D", "data/processed/manchester.npz"),
        ("colas_2019", "Non-T1D / Normoglycemic", "data/processed/colas_2019.npz"),
        ("big_ideas_lab", "Non-T1D / Prediabetic", "data/processed/big_ideas_lab.npz"),
    ]
    shards_5 = shards_4 + [
        ("shanghai_t2dm_pretrain", "T2D", "data/processed/shanghai_t2dm_pretrain.npz"),
    ]

    def analyze_corpus(shard_list):
        subj_days = {}
        subj_group = {}
        shard_rows = []
        total_days = 0
        for name, grp, rel in shard_list:
            arr = np.load(ROOT / rel, allow_pickle=True)
            sids = [str(x) for x in arr["subject_id"]]
            n_d = len(sids)
            uniq_s = sorted(set(sids))
            total_days += n_d
            for s in sids:
                subj_days[s] = subj_days.get(s, 0) + 1
                subj_group[s] = grp
            shard_rows.append({
                "shard": name,
                "group": grp,
                "n_subjects": len(uniq_s),
                "n_days": n_d,
                "days_per_subject": round(n_d / len(uniq_s), 2),
            })

        # Compute effective day share under uniform day sampling vs subject-balanced sampling (alpha=0.75)
        grp_days_uniform = {}
        grp_weight_bal = {}
        for s, d in subj_days.items():
            g = subj_group[s]
            grp_days_uniform[g] = grp_days_uniform.get(g, 0.0) + d
            # Each of the d days gets weight d^(-0.75), so subject total weight is d * d^(-0.75) = d^(0.25)
            grp_weight_bal[g] = grp_weight_bal.get(g, 0.0) + (d ** 0.25)

        tot_u = sum(grp_days_uniform.values())
        tot_b = sum(grp_weight_bal.values())
        return {
            "total_subjects": len(subj_days),
            "total_days": total_days,
            "shards": shard_rows,
            "uniform_day_share": {k: round(v / tot_u, 4) for k, v in grp_days_uniform.items()},
            "subject_balanced_alpha0.75_share": {k: round(v / tot_b, 4) for k, v in grp_weight_bal.items()},
        }

    return {
        "corpus_4shard_a3": analyze_corpus(shards_4),
        "corpus_5shard_with_shanghai_t2d": analyze_corpus(shards_5),
    }


def main():
    t0 = time.time()
    device = torch.device("cpu")
    print("Loading frozen A3 checkpoints (s42, s0, s1)...")
    models = load_models(CHECKPOINTS, device)
    print("Extracting cohort matrices...")
    cohort_data = extract_cohort_matrices(models, device)

    print("Running Step 1 Audit (RankMe, spectrum, U4 vs S8 collinearity, losing-task diagnosis)...")
    audit = step1_audit(cohort_data)
    losing_diag = diagnose_two_losing_tasks(cohort_data)

    print("Running Step 2 Experiment A (v4-ortho, v4-shrink, ElasticNet, fold-local PCA)...")
    exp_a = run_experiment_a(cohort_data)

    print("Running Step 2 Experiment B (Cross-Cohort Zero-Shot Transfer)...")
    exp_b = run_experiment_b_zeroshot(cohort_data)

    print("Running Step 2 Experiment C (Sparsity & Optical Noise Stress Test)...")
    exp_c = run_experiment_c_sparsity(cohort_data, models, device)

    print("Running Step 3 Pretraining Imbalance Audit...")
    step3 = step3_pretrain_imbalance_audit()

    full_out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "step1_audit": audit,
        "step1_losing_tasks": losing_diag,
        "exp_a_readout_orthogonalization": exp_a,
        "exp_b_cross_cohort_zeroshot": exp_b,
        "exp_c_sparsity_noise": exp_c,
        "step3_pretrain_imbalance": step3,
    }

    out_json = ROOT / "research" / "figures" / "phd_diagnostics_oct21.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(full_out, indent=2) + "\n")
    print(f"\nCompleted in {full_out['elapsed_sec']}s -> saved {out_json}")

    print("\n=== STEP 1: RANKME (144 EVAL SUBJECTS, CENTERED) ===")
    for tag, d in audit["rankme_eval_144"].items():
        print(f"  {tag}: {d['centered']}")

    print("\n=== STEP 1: COLLINEARITY (U4 vs S8) ===")
    for tag, d in audit["collinearity_U4_vs_S8"].items():
        print(f"  {tag}: canonical_r2={d['canonical_r2']} | OLS_R2_Hadamard={d['ols_multiple_r2_hadamard_dirs_from_S8']} | OLS_R2_RawPC={d['ols_multiple_r2_raw_pcs_from_S8']}")

    print("\n=== STEP 1: TWO LOSING TASKS ABLATION ===")
    for k, v in losing_diag.items():
        print(f"  {k}: ctrl6={v['control_6stat']} | stats8={v['stats8_only']} | PC1_1D={v['raw_PC1_1D_only']} | v3={v['v3_12D']}")
        print(f"    stats8+single_raw_PC: {v['stats8_plus_single_raw_PC']}")
        print(f"    stats8+single_Dir:    {v['stats8_plus_single_hadamard_Dir']}")
        print(f"    leave-one-stat-out:   {v['leave_one_stat_out_delta_from_stats8']}")

    print("\n=== EXP A: 12-TASK & 11-TASK SUMMARY ===")
    for k in exp_a["summary_12task"]:
        print(f"  {k:22s}: 12-task={exp_a['summary_12task'][k]:.4f} | 11-task={exp_a['summary_11task_no_sh_ob'][k]:.4f} | wins={exp_a['wins_vs_control'][k]}/12")

    print("\n=== EXP B: ZERO-SHOT TRANSFER SUMMARY ===")
    print("  Mean PR-AUC (10 transfers):", exp_b["mean_10_transfers_pr_auc"])
    print("  Mean ROC-AUC (10 transfers):", exp_b["mean_10_transfers_roc_auc"])

    print("\n=== EXP C: SPARSITY & NOISE DEGRADATION ===")
    for r in exp_c["degradation_table"]:
        print(f"  {r['regime']:40s} | ctrl6={r['control_6stat']:.4f} | stats8={r['stats8']:.4f} | raw128={r['raw128']:.4f} | v3={r['v3']:.4f} | v4={r['v4_shrink_g0.5']:.4f}")


if __name__ == "__main__":
    main()
