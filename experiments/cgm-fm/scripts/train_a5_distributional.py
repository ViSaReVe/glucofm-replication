#!/usr/bin/env python
"""
Entry 06 in research_log_oct23_onwards.md:
1. Train 3 seeds (s42, s0, s1) of A5 Distributional + Multi-Rate JEPA
   (`a5_dist_{s42,s0,s1}`):
   - Initialized from the 120-epoch `a3_masktoken_{s42,s0,s1}` checkpoints
   - Trained on the 5 patient-disjoint pretraining shards (`colas_2019_seg`,
     `big_ideas_lab`, `azt1d`, `manchester`, `shanghai_t2dm_gfm43` = 305 subjects,
     3,703 windows) with 15-minute subsampling augmentation (p=0.35),
     subject-balanced sampling (alpha=0.5), and the auxiliary functional
     reconstruction head (`dist_recon_weight=2.5`) so the pure 128-D encoder
     linearly embeds physical glycemic functionals and 15-min T2D dynamics.
   - At inference time, `func_head` is discarded; `encode(pca_path=None)` outputs
     only the pure 128-D neural embedding (`raw128`).
2. Evaluate 3-seed A5 vs 3-seed A3 vs GlucoFM on:
   - GlucoFM Table 3 (11 public cells, window-level & subject-level)
   - GlucoFM Table 5 (`CGMacros <-> Hall` zero-split cross-dataset transfer)
   - Held-out Benchmark Track 2 (5-Day Insulin Resistance with Mean, Mean+Max,
     and Peak+Excursion multi-day pooling, plus demographic subgroups).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA, count_trainable_params  # noqa: E402
from cgmfm.splits import load_split  # noqa: E402
from cgmfm.system import aggregate_multiday_representations  # noqa: E402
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
from train_and_eval_a4 import (  # noqa: E402
    MultiRateCGMDataset,
    ensure_segment_shards,
    fit_and_save_pretrain_pca,
)


def train_a5_seed(tag: str, seed: int, shard_paths: list[Path], epochs: int = 25) -> GlucoFMStyleJEPA:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ds = MultiRateCGMDataset(shard_paths, p_15min=0.35, seed=seed)
    counts: dict[str, int] = {}
    for _, _, sid, _ in ds.items:
        counts[sid] = counts.get(sid, 0) + 1
    weights = torch.DoubleTensor([counts[sid] ** (-0.5) for _, _, sid, _ in ds.items])
    sampler = WeightedRandomSampler(
        weights=weights, num_samples=len(ds), replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(ds, batch_size=128, sampler=sampler, drop_last=True)

    run_name = f"a5_dist_{tag}"
    pca_out = ROOT / "models" / "pca" / f"a3_top4_{run_name}.npz"
    parent_ckpt = torch.load(ROOT / f"models/checkpoints/a3_masktoken_{tag}/best.pt", map_location="cpu", weights_only=False)

    model = GlucoFMStyleJEPA(
        vicreg_var_weight=25.0, vicreg_cov_weight=1.0,
        dist_recon_weight=2.5, pca_path=pca_out,
    )
    model.load_state_dict(parent_ckpt["model"], strict=False)
    model = model.to(device)

    # Use a gentle backbone LR (5e-5) so the 120-epoch A3 geometry is preserved while
    # the distributional head (1e-3) pulls the 8 physical functionals into the 128-D linear span.
    opt = torch.optim.AdamW([
        {"params": list(model.context_encoder.parameters()) + list(model.predictor.parameters()) +
                   list(model.td_state.parameters()) + list(model.td_event.parameters()), "lr": 5e-5},
        {"params": list(model.func_head.parameters()), "lr": 1e-3},
    ], weight_decay=1e-2)

    t0 = time.time()
    best_loss = float("inf")
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for batch in loader:
            v = batch["values"].to(device)
            m = batch["mask"].to(device)
            out = model(v, m)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_target_ema(0.996)
            tot += float(out["loss"].item())
            nb += 1
        avg_l = tot / max(nb, 1)
        if avg_l < best_loss:
            best_loss = avg_l
    print(f"  Trained {run_name} ({epochs} epochs on {device}, params={count_trainable_params(model):,}) in {time.time()-t0:.1f}s | loss={best_loss:.4f}", flush=True)

    model_cpu = model.to("cpu").eval()
    fit_and_save_pretrain_pca(model_cpu, shard_paths, pca_out)
    run_dir = ROOT / "models" / "checkpoints" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epochs,
        "model": model_cpu.state_dict(),
        "model_config": model_cpu.model_config,
        "loss": best_loss,
        "args": {"shards": [str(p.relative_to(ROOT)) for p in shard_paths], "seed": seed, "parent": f"a3_masktoken_{tag}"},
    }, run_dir / "best.pt")
    return model_cpu


def evaluate_a5_suite(a5_models: dict[str, GlucoFMStyleJEPA], a3_models: dict[str, GlucoFMStyleJEPA]):
    # 1. GlucoFM Table 3 (11 Public Cells)
    print("\n=====================================================================", flush=True)
    print("1. GlucoFM Table 3 (11 Public Cells): 3-Seed A3 vs 3-Seed A5", flush=True)
    print("=====================================================================", flush=True)
    loaders = [
        ("cgmacros", load_cgmacros_cohort),
        ("shanghai_t2dm", load_shanghai_t2dm_cohort),
        ("hall", load_hall_cohort),
    ]
    cells_t3 = []
    cohort_cache = {}
    for cohort, loader_fn in loaders:
        v, m, sid, labels, tasks = loader_fn()
        cohort_cache[cohort] = (v, m, sid, labels, tasks)
        feats = {"control6": control6(v, m)}
        for tag in ["s42", "s0", "s1"]:
            for k, X in encode_windows(a3_models[tag], v, m).items():
                feats[f"a3_{k}_{tag}"] = X
            for k, X in encode_windows(a5_models[tag], v, m).items():
                feats[f"a5_{k}_{tag}"] = X

        for task in tasks:
            lab = labels[task].reindex(sid)
            keep = lab.notna().values
            y = lab.values[keep].astype(int)
            groups = sid[keep]
            n_classes = 3 if task == "diabetes3" else 2
            row = {
                "cohort": cohort, "task": task,
                "glucofm": GLUCOFM_TABLE3_PR[(cohort, task)]["GlucoFM"],
                "window": {}, "subject": {},
            }
            for rep, prefix in [("control6", None), ("a3_raw128", "a3_raw128"), ("a3_v3", "a3_v3"),
                                ("a5_raw128", "a5_raw128"), ("a5_v3", "a5_v3")]:
                keys = ["control6"] if prefix is None else [f"{prefix}_{t}" for t in ["s42", "s0", "s1"]]
                w_sc = [score_window_level(feats[k][keep], y, groups, n_classes, 10)[0] for k in keys]
                s_sc = [score_subject_level(feats[k][keep], y, groups, n_classes, 10)[0] for k in keys]
                row["window"][rep] = round(100.0 * float(np.mean(w_sc)), 1)
                row["subject"][rep] = round(100.0 * float(np.mean(s_sc)), 1)
            cells_t3.append(row)
            w = row["window"]
            print(f"  {cohort:14s} {task:20s} | GFM={row['glucofm']:4.1f} | "
                  f"A3_r128={w['a3_raw128']:4.1f} -> A5_r128={w['a5_raw128']:4.1f} | "
                  f"A3_v3={w['a3_v3']:4.1f} -> A5_v3={w['a5_v3']:4.1f}", flush=True)

    t3_summary = {
        level: {
            rep: round(float(np.mean([c[level][rep] for c in cells_t3])), 2)
            for rep in ["control6", "a3_raw128", "a3_v3", "a5_raw128", "a5_v3"]
        }
        for level in ["window", "subject"]
    }
    print("  11-Cell Window Mean:", t3_summary["window"], flush=True)
    print("  11-Cell Subject Mean:", t3_summary["subject"], flush=True)

    # 2. GlucoFM Table 5 (CGMacros <-> Hall Zero-Split Cross-Cohort Transfer)
    print("\n=====================================================================", flush=True)
    print("2. GlucoFM Table 5 (CGMacros <-> Hall Transfer): Pure 128-D A3 vs A5", flush=True)
    print("=====================================================================", flush=True)
    cg_v, cg_m, cg_sid, cg_lab, _ = cohort_cache["cgmacros"]
    ha_v, ha_m, ha_sid, ha_lab, _ = cohort_cache["hall"]
    cg_lab = cg_lab.copy()
    cg_lab["diabetes"] = (cg_lab["diabetes3"] >= 1.0).astype(float).where(cg_lab["diabetes3"].notna())

    def ens_reps(v, m):
        a3_r = np.mean([encode_windows(a3_models[t], v, m)["raw128"] for t in ["s42", "s0", "s1"]], axis=0)
        a3_v = np.mean([encode_windows(a3_models[t], v, m)["v3"] for t in ["s42", "s0", "s1"]], axis=0)
        a5_r = np.mean([encode_windows(a5_models[t], v, m)["raw128"] for t in ["s42", "s0", "s1"]], axis=0)
        a5_v = np.mean([encode_windows(a5_models[t], v, m)["v3"] for t in ["s42", "s0", "s1"]], axis=0)
        return {"control6": control6(v, m), "a3_raw128": a3_r, "a3_v3": a3_v, "a5_raw128": a5_r, "a5_v3": a5_v}

    rcg, rha = ens_reps(cg_v, cg_m), ens_reps(ha_v, ha_m)
    transfer_t5 = {}
    for dname, s_sid, s_lab, s_r, t_sid, t_lab, t_r in [
        ("CGMacros->Hall", cg_sid, cg_lab, rcg, ha_sid, ha_lab, rha),
        ("Hall->CGMacros", ha_sid, ha_lab, rha, cg_sid, cg_lab, rcg),
    ]:
        transfer_t5[dname] = {}
        for task in ["diabetes", "insulin_resistance"]:
            ks = s_lab[task].reindex(s_sid).notna().values
            kt = t_lab[task].reindex(t_sid).notna().values
            ys = s_lab[task].reindex(s_sid).values[ks].astype(int)
            yt = t_lab[task].reindex(t_sid).values[kt].astype(int)
            row = {"glucofm_ref": GLUCOFM_TABLE5_REF[dname][task]["GlucoFM"]}
            for rname in ["control6", "a3_raw128", "a5_raw128", "a3_v3", "a5_v3"]:
                Xs, Xt = s_r[rname][ks], t_r[rname][kt]
                sc = StandardScaler().fit(Xs)
                clf = LogisticRegression(max_iter=1000, C=0.2 if "raw128" in rname else 1.0, random_state=0)
                clf.fit(sc.transform(Xs), ys)
                p = clf.predict_proba(sc.transform(Xt))[:, 1]
                row[rname] = {
                    "pr": round(100.0 * float(average_precision_score(yt, p)), 1),
                    "roc": round(100.0 * float(roc_auc_score(yt, p)), 1),
                }
            transfer_t5[dname][task] = row
            print(f"  {dname:15s} | {task:18s} | GFM={row['glucofm_ref']['pr']:.1f}/{row['glucofm_ref']['roc']:.1f} | "
                  f"A3_r128={row['a3_raw128']['pr']:.1f}/{row['a3_raw128']['roc']:.1f} -> "
                  f"A5_r128={row['a5_raw128']['pr']:.1f}/{row['a5_raw128']['roc']:.1f} | "
                  f"A3_v3={row['a3_v3']['pr']:.1f} -> A5_v3={row['a5_v3']['pr']:.1f}", flush=True)

    return {"table3_summary": t3_summary, "table3_cells": cells_t3, "table5_transfer": transfer_t5}


def evaluate_multiday_ir_heldout(a5_models: dict[str, GlucoFMStyleJEPA], a3_models: dict[str, GlucoFMStyleJEPA]):
    print("\n=====================================================================", flush=True)
    print("3. Held-out Benchmark Track 2: 5-Day Insulin Resistance & Peak-Excursion Pooling", flush=True)
    print("=====================================================================", flush=True)
    meta = load_benchmark_metadata().set_index("subject")
    split = load_split(ROOT / "research/splits/shanghai_t2dm_v1.json")
    sh_eval_ids = set(split["eval_ids"])

    ir_rows = []
    subgroup_rows = []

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
        X_a3_v3 = np.mean([encode_windows(a3_models[t], v, m)["v3"] for t in ["s42", "s0", "s1"]], axis=0)
        X_a5_r128 = np.mean([encode_windows(a5_models[t], v, m)["raw128"] for t in ["s42", "s0", "s1"]], axis=0)
        X_a5_v3 = np.mean([encode_windows(a5_models[t], v, m)["v3"] for t in ["s42", "s0", "s1"]], axis=0)

        configs = [
            ("control_6stat_mean", X_ctrl, "mean", 1.0),
            ("direct_no_encoder_mean", X_direct, "mean", 0.2),
            ("a3_v3_mean", X_a3_v3, "mean", 1.0),
            ("a5_raw128_mean", X_a5_r128, "mean", 0.2),
            ("a5_raw128_peak_excursion", X_a5_r128, "peak_excursion", 0.1),
            ("a5_v3_mean", X_a5_v3, "mean", 1.0),
            ("a5_v3_peak_excursion", X_a5_v3, "peak_excursion", 0.5),
        ]

        row_scores = {}
        oof_best = None
        subj_order = None
        ys_order = None

        for cname, X_w, mode, c_reg in configs:
            Xs, subj = aggregate_multiday_representations(X_w, v, m, s, max_days=5, mode=mode)
            ys = np.array([yv[s == u][0] for u in subj])
            subj_order, ys_order = subj, ys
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
            row_scores[cname] = {
                "pr_auc": round(100.0 * float(np.mean(aps)), 2),
                "roc_auc": round(100.0 * float(np.mean(rocs)), 2),
            }
            if cname == "a5_v3_peak_excursion":
                oof_best = oof_p / np.maximum(oof_c, 1)

        ir_rows.append({
            "cohort": cohort,
            "n_subjects": int(len(subj_order)),
            "n_pos": int(ys_order.sum()),
            "scores_5d": row_scores,
        })
        print(f"  [{cohort:14s}] Control={row_scores['control_6stat_mean']['pr_auc']:.1f}% | "
              f"Direct={row_scores['direct_no_encoder_mean']['pr_auc']:.1f}% | "
              f"A3_v3={row_scores['a3_v3_mean']['pr_auc']:.1f}% | "
              f"A5_r128_peak={row_scores['a5_raw128_peak_excursion']['pr_auc']:.1f}% (ROC {row_scores['a5_raw128_peak_excursion']['roc_auc']:.1f}%) | "
              f"A5_v3_mean={row_scores['a5_v3_mean']['pr_auc']:.1f}% | "
              f"A5_v3_peak={row_scores['a5_v3_peak_excursion']['pr_auc']:.1f}% (ROC {row_scores['a5_v3_peak_excursion']['roc_auc']:.1f}%)", flush=True)

        # Subgroup breakdown for A5_v3_peak_excursion
        df_sub = pd.DataFrame({
            "subject": subj_order, "y": ys_order, "prob": oof_best,
            "sex": [meta.loc[u, "sex"] for u in subj_order],
            "age_group": ["<50" if meta.loc[u, "age"] < 50 else ">=50" for u in subj_order],
            "race": [meta.loc[u, "race"] for u in subj_order],
        })
        for col in ["sex", "age_group", "race"]:
            for val, grp in df_sub.groupby(col):
                if val == "Unknown" or len(grp) < 5 or grp["y"].nunique() < 2:
                    continue
                subgroup_rows.append({
                    "cohort": cohort, "grouping": col, "subgroup": val,
                    "n": int(len(grp)), "n_pos": int(grp["y"].sum()),
                    "pr_auc": round(100.0 * float(average_precision_score(grp["y"], grp["prob"])), 1),
                    "roc_auc": round(100.0 * float(roc_auc_score(grp["y"], grp["prob"])), 1),
                })

    mean_summary = {
        k: {
            "pr_auc": round(float(np.mean([r["scores_5d"][k]["pr_auc"] for r in ir_rows])), 2),
            "roc_auc": round(float(np.mean([r["scores_5d"][k]["roc_auc"] for r in ir_rows])), 2),
        }
        for k in ir_rows[0]["scores_5d"]
    }
    print("  3-Cohort 5-Day IR Mean:", mean_summary, flush=True)
    return {"by_cohort": ir_rows, "mean_3cohort": mean_summary, "subgroups_a5_peak": subgroup_rows}


def main():
    ensure_segment_shards()
    seg_dir = ROOT / "data" / "processed" / "segments_24h"
    shards_gfm = [
        seg_dir / "colas_2019_seg.npz",
        ROOT / "data/processed/big_ideas_lab.npz",
        ROOT / "data/processed/azt1d.npz",
        ROOT / "data/processed/manchester.npz",
        seg_dir / "shanghai_t2dm_gfm43.npz",
    ]

    a3_models = {}
    for tag in ["s42", "s0", "s1"]:
        ckpt = torch.load(ROOT / f"models/checkpoints/a3_masktoken_{tag}/best.pt", map_location="cpu", weights_only=False)
        m = GlucoFMStyleJEPA(**ckpt.get("model_config", {})).eval()
        m.load_state_dict(ckpt["model"])
        a3_models[tag] = m

    print("=== Step 1: Training 3-Seed A5 Distributional + Multi-Rate JEPA ===", flush=True)
    a5_models = {
        tag: train_a5_seed(tag, seed, shards_gfm, epochs=25)
        for tag, seed in [("s42", 42), ("s0", 0), ("s1", 1)]
    }

    gfm_res = evaluate_a5_suite(a5_models, a3_models)
    ir_res = evaluate_multiday_ir_heldout(a5_models, a3_models)

    out_path = ROOT / "research" / "figures" / "a5_distributional_and_multiday_oct23.json"
    out_path.write_text(json.dumps({
        "glucofm_benchmarks": gfm_res,
        "heldout_track2_multiday_ir": ir_res,
    }, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
