#!/usr/bin/env python
"""
Extract exact out-of-fold predictions, ground-truth label distributions,
raw biomarker values, PR curves, and ablation numbers for A3-TopK v3 (0.7352),
and save to research/figures/eval_07352_details.json.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA  # noqa: E402
import eval_harness as eh  # noqa: E402


CHECKPOINTS = [
    ("s42", "models/checkpoints/a3_masktoken_s42/best.pt"),
    ("s0", "models/checkpoints/a3_masktoken_s0/best.pt"),
    ("s1", "models/checkpoints/a3_masktoken_s1/best.pt"),
]
SEEDS = list(range(10))
COHORTS = ["cgmacros", "shanghai_split", "hall"]

TASK_META = {
    ("cgmacros", "diabetes"): {
        "short": "CGMacros · Diabetes",
        "rule": "HbA1c ≥ 6.5%",
        "unit": "%",
    },
    ("cgmacros", "insulin_resistance"): {
        "short": "CGMacros · Insulin Res.",
        "rule": "HOMA-IR ≥ 2.5",
        "unit": "HOMA-IR",
    },
    ("cgmacros", "hyperlipidemia"): {
        "short": "CGMacros · Hyperlipidemia",
        "rule": "TG ≥ 150 or LDL ≥ 130 mg/dL",
        "unit": "mg/dL",
    },
    ("cgmacros", "obesity"): {
        "short": "CGMacros · Obesity",
        "rule": "BMI ≥ 30 kg/m²",
        "unit": "kg/m²",
    },
    ("shanghai_split", "hypoglycemia"): {
        "short": "Shanghai · Hypoglycemia",
        "rule": "Clinical Hypoglycemia = Yes",
        "unit": "binary",
    },
    ("shanghai_split", "hyperlipidemia"): {
        "short": "Shanghai · Hyperlipidemia",
        "rule": "TG ≥ 1.7 or LDL ≥ 3.4 mmol/L",
        "unit": "mmol/L",
    },
    ("shanghai_split", "obesity"): {
        "short": "Shanghai · Obesity",
        "rule": "BMI ≥ 30 kg/m²",
        "unit": "kg/m²",
    },
    ("hall", "diabetes"): {
        "short": "Hall · Diabetes/Pre-D",
        "rule": "ADA Pre-Diabetic or Diabetic",
        "unit": "ADA class",
    },
    ("hall", "glucotype_severe"): {
        "short": "Hall · Severe Glucotype",
        "rule": "Hall Glucotype == Severe",
        "unit": "class",
    },
    ("hall", "insulin_resistance"): {
        "short": "Hall · Insulin Res. (SSPG)",
        "rule": "SSPG ≥ 120 mg/dL",
        "unit": "mg/dL",
    },
    ("hall", "hyperlipidemia"): {
        "short": "Hall · Hyperlipidemia",
        "rule": "TG ≥ 150 or LDL ≥ 130 mg/dL",
        "unit": "mg/dL",
    },
    ("hall", "obesity"): {
        "short": "Hall · Obesity",
        "rule": "BMI ≥ 30 kg/m²",
        "unit": "kg/m²",
    },
}


def embed_subjects_mode(model: GlucoFMStyleJEPA, shard_path: Path, device, mode: str) -> pd.DataFrame:
    """mode in {'v3', 'stats8', 'raw128'}"""
    arr = np.load(shard_path, allow_pickle=True)
    values, mask, subject_id = arr["values"], arr["mask"], arr["subject_id"]
    values_norm = np.where(mask, (values - 120.0) / 40.0, 0.0)

    embeddings = {}
    counts = {}
    batch = 256
    with torch.no_grad():
        for i in range(0, len(values_norm), batch):
            v = torch.from_numpy(values_norm[i:i + batch]).float().to(device)
            m = torch.from_numpy(mask[i:i + batch]).bool().to(device)
            if mode == "v3":
                emb = model.encode(v, m).cpu().numpy()
            elif mode == "raw128":
                emb = model.encode(v, m, pca_path=None).cpu().numpy()
            elif mode == "stats8":
                emb = model.encode(v, m)[:, 4:].cpu().numpy()
            else:
                raise ValueError(mode)
            for j, sid in enumerate(subject_id[i:i + batch]):
                embeddings.setdefault(sid, np.zeros_like(emb[j]))
                embeddings[sid] += emb[j]
                counts[sid] = counts.get(sid, 0) + 1
    rows = []
    for sid, vec in embeddings.items():
        vec = vec / counts[sid]
        rows.append({"subject": str(sid), "embedding": vec, "n_days": int(counts[sid])})
    return pd.DataFrame(rows)


def run_oof_probe(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 0):
    if y.sum() < n_splits or (len(y) - y.sum()) < n_splits:
        n_splits = max(2, min(int(y.sum()), int(len(y) - y.sum())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_scores = []
    oof_probs = np.zeros(len(y), dtype=np.float64)
    coefs = []
    for train_idx, test_idx in skf.split(X, y):
        scaler = StandardScaler().fit(X[train_idx])
        X_train, X_test = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(X_train, y[train_idx])
        prob = clf.predict_proba(X_test)[:, 1]
        oof_probs[test_idx] = prob
        fold_scores.append(float(average_precision_score(y[test_idx], prob)))
        coefs.append(clf.coef_[0].copy())
    return {
        "mean_ap": float(np.mean(fold_scores)),
        "std_ap": float(np.std(fold_scores)),
        "k_folds": int(n_splits),
        "fold_scores": fold_scores,
        "oof_probs": oof_probs,
        "mean_coef": np.mean(coefs, axis=0),
    }


def main():
    device = torch.device("cpu")
    models = {}
    for tag, rel_path in CHECKPOINTS:
        ckpt = torch.load(ROOT / rel_path, map_location=device, weights_only=False)
        m = GlucoFMStyleJEPA(**ckpt.get("model_config", {})).to(device)
        m.load_state_dict(ckpt["model"])
        m.eval()
        models[tag] = m

    # Precompute aligned subject tables per cohort
    cohort_info = {}
    tasks_output = []

    for cohort_name in COHORTS:
        cfg = eh.COHORTS[cohort_name]
        shard_path = ROOT / cfg["shard"]
        hc_df = eh.handcrafted_features(shard_path)
        labels = cfg["labels"]()

        # Use s42 v3 first to align frame
        emb_s42_v3 = embed_subjects_mode(models["s42"], shard_path, device, "v3")
        df_base = eh.align_cohort_frames(emb_s42_v3, hc_df, labels, cohort_name)
        split_ids = eh.cohort_eval_ids(cfg)
        if split_ids is not None:
            df_base = df_base[df_base["subject"].isin(split_ids)].reset_index(drop=True)

        subjects = list(df_base["subject"].values)
        n_days_list = [int(x) for x in df_base["n_days"].values]

        # Collect embeddings for all 3 checkpoints and modes aligned to `subjects`
        X_by_ckpt_mode = {}
        for tag, m in models.items():
            for mode in ["v3", "raw128", "stats8"]:
                edf = embed_subjects_mode(m, shard_path, device, mode).set_index("subject").loc[subjects]
                X_by_ckpt_mode[(tag, mode)] = np.stack(edf["embedding"].values)

        X_hc = np.stack(df_base["hc_embedding"].values)

        cohort_info[cohort_name] = {
            "n_subjects": len(subjects),
            "n_days_total": int(sum(n_days_list)),
            "n_days_mean": float(np.mean(n_days_list)),
            "n_days_min": int(np.min(n_days_list)),
            "n_days_max": int(np.max(n_days_list)),
            "subjects": subjects,
        }

        for task in cfg["tasks"]:
            keep = df_base[task].notna().values
            n_total = len(df_base)
            n_dropped = int((~keep).sum())
            y = df_base.loc[keep, task].astype(int).values
            subj_kept = [s for s, k in zip(subjects, keep) if k]
            days_kept = [d for d, k in zip(n_days_list, keep) if k]
            n = int(len(y))
            n_pos = int(y.sum())
            n_neg = int(n - n_pos)
            prevalence = float(y.mean())

            # Evaluate across checkpoints and seeds
            v3_ap_grid = np.zeros((len(CHECKPOINTS), len(SEEDS)))
            raw128_ap_grid = np.zeros((len(CHECKPOINTS), len(SEEDS)))
            stats8_ap_grid = np.zeros((len(CHECKPOINTS), len(SEEDS)))
            hc_ap_seeds = np.zeros(len(SEEDS))

            v3_oof_all = np.zeros((len(CHECKPOINTS), len(SEEDS), n))
            raw128_oof_all = np.zeros((len(CHECKPOINTS), len(SEEDS), n))
            stats8_oof_all = np.zeros((len(CHECKPOINTS), len(SEEDS), n))
            hc_oof_all = np.zeros((len(SEEDS), n))
            v3_coefs_all = []

            k_folds_used = 5
            for s_idx, seed in enumerate(SEEDS):
                res_hc = run_oof_probe(X_hc[keep], y, seed=seed)
                hc_ap_seeds[s_idx] = res_hc["mean_ap"]
                hc_oof_all[s_idx] = res_hc["oof_probs"]
                k_folds_used = res_hc["k_folds"]

                for c_idx, (tag, _) in enumerate(CHECKPOINTS):
                    res_v3 = run_oof_probe(X_by_ckpt_mode[(tag, "v3")][keep], y, seed=seed)
                    v3_ap_grid[c_idx, s_idx] = res_v3["mean_ap"]
                    v3_oof_all[c_idx, s_idx] = res_v3["oof_probs"]
                    v3_coefs_all.append(res_v3["mean_coef"])

                    res_128 = run_oof_probe(X_by_ckpt_mode[(tag, "raw128")][keep], y, seed=seed)
                    raw128_ap_grid[c_idx, s_idx] = res_128["mean_ap"]
                    raw128_oof_all[c_idx, s_idx] = res_128["oof_probs"]

                    res_s8 = run_oof_probe(X_by_ckpt_mode[(tag, "stats8")][keep], y, seed=seed)
                    stats8_ap_grid[c_idx, s_idx] = res_s8["mean_ap"]
                    stats8_oof_all[c_idx, s_idx] = res_s8["oof_probs"]

            # Subject-level ensemble out-of-fold probability (mean across 3 ckpts x 10 seeds = 30 OOF runs)
            subj_prob_v3_mean = v3_oof_all.mean(axis=(0, 1))
            subj_prob_v3_std = v3_oof_all.std(axis=(0, 1))
            subj_prob_hc_mean = hc_oof_all.mean(axis=0)
            subj_prob_128_mean = raw128_oof_all.mean(axis=(0, 1))
            subj_prob_s8_mean = stats8_oof_all.mean(axis=(0, 1))

            # Pooled PR curves on subject-averaged OOF probabilities + interpolated across runs
            recall_grid = np.linspace(0.0, 1.0, 101)

            def interp_pr_curve(oof_runs_2d: np.ndarray):
                prec_curves = []
                for r in range(oof_runs_2d.shape[0]):
                    p, rec, _ = precision_recall_curve(y, oof_runs_2d[r])
                    # precision_recall_curve returns decreasing recall; reverse it
                    rec_rev = rec[::-1]
                    p_rev = np.maximum.accumulate(p)[::-1]
                    prec_interp = np.interp(recall_grid, rec_rev, p_rev)
                    prec_curves.append(prec_interp)
                prec_curves = np.array(prec_curves)
                return {
                    "mean": [round(float(x), 4) for x in prec_curves.mean(axis=0)],
                    "std": [round(float(x), 4) for x in prec_curves.std(axis=0)],
                }

            pr_curve_v3 = interp_pr_curve(v3_oof_all.reshape(-1, n))
            pr_curve_hc = interp_pr_curve(hc_oof_all)
            pr_curve_128 = interp_pr_curve(raw128_oof_all.reshape(-1, n))

            pos_probs = subj_prob_v3_mean[y == 1]
            neg_probs = subj_prob_v3_mean[y == 0]
            hc_pos_probs = subj_prob_hc_mean[y == 1]
            hc_neg_probs = subj_prob_hc_mean[y == 0]

            meta = TASK_META[(cohort_name, task)]
            tasks_output.append({
                "cohort": cohort_name,
                "task": task,
                "short_name": meta["short"],
                "clinical_rule": meta["rule"],
                "n": n,
                "n_total_cohort": n_total,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "n_dropped": n_dropped,
                "prevalence": round(prevalence, 4),
                "k_folds": k_folds_used,
                "v3_pr_auc_mean": round(float(v3_ap_grid.mean()), 4),
                "v3_pr_auc_ckpt_std": round(float(v3_ap_grid.mean(axis=1).std()), 4),
                "v3_pr_auc_seed_std": round(float(v3_ap_grid.mean(axis=0).std()), 4),
                "v3_by_ckpt": {
                    tag: round(float(v3_ap_grid[i].mean()), 4)
                    for i, (tag, _) in enumerate(CHECKPOINTS)
                },
                "stats8_pr_auc_mean": round(float(stats8_ap_grid.mean()), 4),
                "raw128_pr_auc_mean": round(float(raw128_ap_grid.mean()), 4),
                "control_pr_auc_mean": round(float(hc_ap_seeds.mean()), 4),
                "control_pr_auc_seed_std": round(float(hc_ap_seeds.std()), 4),
                "beats_control": bool(v3_ap_grid.mean() > hc_ap_seeds.mean()),
                "delta_vs_control": round(float(v3_ap_grid.mean() - hc_ap_seeds.mean()), 4),
                "delta_vs_raw128": round(float(v3_ap_grid.mean() - raw128_ap_grid.mean()), 4),
                "delta_vs_stats8": round(float(v3_ap_grid.mean() - stats8_ap_grid.mean()), 4),
                "oof_roc_auc_v3": round(float(roc_auc_score(y, subj_prob_v3_mean)), 4),
                "oof_roc_auc_control": round(float(roc_auc_score(y, subj_prob_hc_mean)), 4),
                "pred_dist_v3": {
                    "pos_mean": round(float(pos_probs.mean()), 4),
                    "pos_std": round(float(pos_probs.std()), 4),
                    "pos_median": round(float(np.median(pos_probs)), 4),
                    "pos_q25": round(float(np.percentile(pos_probs, 25)), 4),
                    "pos_q75": round(float(np.percentile(pos_probs, 75)), 4),
                    "neg_mean": round(float(neg_probs.mean()), 4),
                    "neg_std": round(float(neg_probs.std()), 4),
                    "neg_median": round(float(np.median(neg_probs)), 4),
                    "neg_q25": round(float(np.percentile(neg_probs, 25)), 4),
                    "neg_q75": round(float(np.percentile(neg_probs, 75)), 4),
                    "separation_gap": round(float(pos_probs.mean() - neg_probs.mean()), 4),
                },
                "pred_dist_control": {
                    "pos_mean": round(float(hc_pos_probs.mean()), 4),
                    "neg_mean": round(float(hc_neg_probs.mean()), 4),
                    "separation_gap": round(float(hc_pos_probs.mean() - hc_neg_probs.mean()), 4),
                },
                "mean_standardized_coef_12d": [round(float(x), 4) for x in np.mean(v3_coefs_all, axis=0)],
                "subjects": [
                    {
                        "id": subj_kept[i],
                        "y": int(y[i]),
                        "n_days": int(days_kept[i]),
                        "p_v3": round(float(subj_prob_v3_mean[i]), 4),
                        "p_v3_std": round(float(subj_prob_v3_std[i]), 4),
                        "p_control": round(float(subj_prob_hc_mean[i]), 4),
                        "p_raw128": round(float(subj_prob_128_mean[i]), 4),
                        "p_stats8": round(float(subj_prob_s8_mean[i]), 4),
                    }
                    for i in range(n)
                ],
                "pr_curves": {
                    "recall_grid": [round(float(x), 2) for x in recall_grid],
                    "v3": pr_curve_v3,
                    "control": pr_curve_hc,
                    "raw128": pr_curve_128,
                },
            })

    summary = {
        "overall_12task": {
            "v3": round(float(np.mean([t["v3_pr_auc_mean"] for t in tasks_output])), 4),
            "stats8": round(float(np.mean([t["stats8_pr_auc_mean"] for t in tasks_output])), 4),
            "raw128": round(float(np.mean([t["raw128_pr_auc_mean"] for t in tasks_output])), 4),
            "control": round(float(np.mean([t["control_pr_auc_mean"] for t in tasks_output])), 4),
            "prevalence": round(float(np.mean([t["prevalence"] for t in tasks_output])), 4),
            "beats_control_count": int(sum(1 for t in tasks_output if t["beats_control"])),
        },
        "overall_11task_no_sh_ob": {
            "v3": round(float(np.mean([t["v3_pr_auc_mean"] for t in tasks_output if not (t["cohort"] == "shanghai_split" and t["task"] == "obesity")])), 4),
            "stats8": round(float(np.mean([t["stats8_pr_auc_mean"] for t in tasks_output if not (t["cohort"] == "shanghai_split" and t["task"] == "obesity")])), 4),
            "raw128": round(float(np.mean([t["raw128_pr_auc_mean"] for t in tasks_output if not (t["cohort"] == "shanghai_split" and t["task"] == "obesity")])), 4),
            "control": round(float(np.mean([t["control_pr_auc_mean"] for t in tasks_output if not (t["cohort"] == "shanghai_split" and t["task"] == "obesity")])), 4),
            "prevalence": round(float(np.mean([t["prevalence"] for t in tasks_output if not (t["cohort"] == "shanghai_split" and t["task"] == "obesity")])), 4),
        },
        "feature_names_12d": [
            "PC1 (Mean Level)", "PC2 (Excursion Shape)", "PC3 (Diurnal Phase)", "PC4 (Spike Asymmetry)",
            "Mean Glucose", "Glucose SD", "% Time < 70 mg/dL", "% Time > 180 mg/dL",
            "Max 30m |dG/dt|", "Nocturnal Mean (00-06h)", "ACF(30m) Momentum", "ACF(0-3h) Persistence"
        ],
        "cohorts": cohort_info,
        "tasks": tasks_output,
    }

    out_path = ROOT / "research" / "figures" / "eval_07352_details.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_path}")
    print("Overall 12-task:", summary["overall_12task"])
    print("Overall 11-task:", summary["overall_11task_no_sh_ob"])


if __name__ == "__main__":
    main()
