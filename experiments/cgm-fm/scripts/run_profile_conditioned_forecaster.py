#!/usr/bin/env python
"""
Entry 05 in research_log_oct23_onwards.md:
Train & evaluate ProfileConditionedForecaster (src/cgmfm/system.py) across
3 seeds (s42, s0, s1) on all 7 commercial-clean pretraining shards (379 subjects),
testing whether conditioning the 2-hour causal forecaster on the subject's
strictly causal multi-day metabolic profile improves +30m, +60m, and +120m
forecasting (both Zero-Shot and 5-fold CV Calibrated) on CGMacros and Hall.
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
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cgmfm.model import GlucoFMStyleJEPA, count_trainable_params  # noqa: E402
from cgmfm.system import (  # noqa: E402
    ProfileConditionedForecaster,
    compute_causal_subject_profile,
    compute_causal_window_profile,
)
from run_gluformer_and_forecaster import (  # noqa: E402
    ShortWindowForecaster,
    clarke_zone_ab_pct,
)


def build_profile_forecast_pairs(
    shard_paths: list[Path],
    jepa_model: GlucoFMStyleJEPA,
    stride: int = 12,
):
    X_list, P_list, Y_list, s_list = [], [], [], []
    idx48 = np.arange(48)
    for p in shard_paths:
        a = np.load(p, allow_pickle=True)
        vals = a["values"].astype(np.float32)
        msks = a["mask"].astype(bool)
        sids = a["subject_id"].astype(str)
        day_profs = compute_causal_subject_profile(vals, msks, sids, jepa_model)

        seen_subj: set[str] = set()
        for i, (v, m, sid) in enumerate(zip(vals, msks, sids)):
            has_prior = sid in seen_subj
            seen_subj.add(sid)
            if m.sum() < 60:
                continue
            for t in range(24, 288 - 24, stride):
                w_m = m[t - 24:t + 24]
                if w_m[:24].mean() < 0.75 or w_m[24:].mean() < 0.75 or not m[t - 1]:
                    continue
                w_v = np.interp(idx48, idx48[w_m], v[t - 24:t + 24][w_m])
                w_norm = (np.clip(w_v, 40.0, 450.0) - 120.0) / 40.0
                prof = compute_causal_window_profile(day_profs[i], v, m, t, has_prior)
                X_list.append(w_norm[:24].astype(np.float32))
                P_list.append(prof.astype(np.float32))
                Y_list.append(w_norm[24:].astype(np.float32))
                s_list.append(sid)
    return np.stack(X_list), np.stack(P_list), np.stack(Y_list), np.array(s_list)


def train_profile_forecaster(
    X: np.ndarray,
    P: np.ndarray,
    Y: np.ndarray,
    sids: np.ndarray,
    seed: int = 42,
    epochs: int = 20,
) -> ProfileConditionedForecaster:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    counts: dict[str, int] = {}
    for s in sids:
        counts[s] = counts.get(s, 0) + 1
    weights = torch.DoubleTensor([counts[s] ** (-0.5) for s in sids])
    sampler = WeightedRandomSampler(
        weights, num_samples=min(len(X), 25000), replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(P), torch.from_numpy(Y))
    loader = DataLoader(ds, batch_size=256, sampler=sampler, drop_last=True)

    model = ProfileConditionedForecaster(hidden=128, profile_dim=12).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    h_weights = torch.ones(1, 24, device=device)
    h_weights[0, [5, 11, 23]] = 3.0

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for xb, pb, yb in loader:
            xb, pb, yb = xb.to(device), pb.to(device), yb.to(device)
            pred = model(xb, pb)
            l_val = (F.smooth_l1_loss(pred, yb, reduction="none") * h_weights).mean()
            l_diff = F.smooth_l1_loss(pred[:, 1:] - pred[:, :-1], yb[:, 1:] - yb[:, :-1])
            loss = l_val + 0.5 * l_diff
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
    print(f"  Trained ProfileConditionedForecaster (seed={seed}, params={count_trainable_params(model):,}) in {time.time()-t0:.1f}s (loss={tot/nb:.4f})", flush=True)
    model_cpu = model.to("cpu").eval()
    ckpt_dir = ROOT / "models" / "checkpoints" / f"cgmfm_profile_forecaster_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epochs, "model": model_cpu.state_dict()}, ckpt_dir / "best.pt")
    return model_cpu


def main():
    a3_ckpt = torch.load(ROOT / "models/checkpoints/a3_masktoken_s42/best.pt", map_location="cpu", weights_only=False)
    jepa = GlucoFMStyleJEPA(**a3_ckpt.get("model_config", {})).eval()
    jepa.load_state_dict(a3_ckpt["model"])

    sf_uncond = ShortWindowForecaster(hidden=128).eval()
    sf_uncond.load_state_dict(torch.load(ROOT / "models/checkpoints/cgmfm_forecaster_s42/best.pt", map_location="cpu", weights_only=False)["model"])

    seg_dir = ROOT / "data" / "processed" / "segments_24h"
    shards_all7 = [
        seg_dir / "colas_2019_seg.npz",
        ROOT / "data/processed/big_ideas_lab.npz",
        ROOT / "data/processed/azt1d.npz",
        ROOT / "data/processed/manchester.npz",
        ROOT / "data/processed/shanghai_t2dm_pretrain.npz",
        ROOT / "data/processed/brist1d_open.npz",
        ROOT / "data/processed/hupa_ucm.npz",
    ]
    print("Extracting causal subject profiles & 2h forecast pairs across 7 pretrain shards...", flush=True)
    X_tr, P_tr, Y_tr, S_tr = build_profile_forecast_pairs(shards_all7, jepa, stride=12)
    print(f"Built {len(X_tr)} pairs across {len(set(S_tr))} pretraining subjects.", flush=True)

    pf_models = {
        seed: train_profile_forecaster(X_tr, P_tr, Y_tr, S_tr, seed=seed, epochs=20)
        for seed in [42, 0, 1]
    }

    print("\n=== Evaluating Unconditioned vs Profile-Conditioned Forecaster on CGMacros & Hall ===", flush=True)
    idx24 = np.arange(24)
    results = []

    for cohort, shard_rel in [("cgmacros", "data/processed/cgmacros.npz"), ("hall", "data/processed/hall_2018.npz")]:
        arr = np.load(ROOT / shard_rel, allow_pickle=True)
        values = arr["values"].astype(np.float32)
        mask = arr["mask"].astype(bool)
        sids = arr["subject_id"].astype(str)
        day_profs = compute_causal_subject_profile(values, mask, sids, jepa)

        X_hist, P_win, Y_30, Y_60, Y_120, G_sid, Swing = [], [], [], [], [], [], []
        seen_subj: set[str] = set()
        for i, (day_v, day_m, sid) in enumerate(zip(values, mask, sids)):
            has_prior = sid in seen_subj
            seen_subj.add(sid)
            for t in range(24, 288 - 24, 12):
                hm = day_m[t - 24:t]
                if hm.mean() < 0.8 or not day_m[t - 1] or not (day_m[t + 5] and day_m[t + 11] and day_m[t + 23]):
                    continue
                hv = np.interp(idx24, idx24[hm], day_v[t - 24:t][hm]).astype(np.float32)
                prof = compute_causal_window_profile(day_profs[i], day_v, day_m, t, has_prior)
                X_hist.append(hv)
                P_win.append(prof)
                Y_30.append(float(day_v[t + 5]))
                Y_60.append(float(day_v[t + 11]))
                Y_120.append(float(day_v[t + 23]))
                G_sid.append(sid)
                Swing.append(abs(hv[-1] - hv[-7]) >= 15.0)

        X_hist = np.stack(X_hist)
        P_win = np.stack(P_win)
        Y_map = {30: np.array(Y_30), 60: np.array(Y_60), 120: np.array(Y_120)}
        G_sid = np.array(G_sid)
        Swing = np.array(Swing, dtype=bool)

        with torch.no_grad():
            xh_norm = torch.from_numpy((np.clip(X_hist, 40.0, 450.0) - 120.0) / 40.0).float()
            pw_t = torch.from_numpy(P_win).float()
            uncond_mgdl = (sf_uncond(xh_norm).numpy() * 40.0) + 120.0

            pf_seed_preds = {
                seed: (m(xh_norm, pw_t).numpy() * 40.0) + 120.0
                for seed, m in pf_models.items()
            }
            pf_ens_mgdl = np.mean(list(pf_seed_preds.values()), axis=0)

            seq_f, _ = pf_models[42].build_features(xh_norm, pw_t)
            p_emb = pf_models[42].profile_proj(pw_t).unsqueeze(1)
            h_pf = pf_models[42].encoder(pf_models[42].step_proj(seq_f) + p_emb + pf_models[42].pos_emb)[:, -1, :].numpy()

        uniq_s = pd.unique(G_sid)
        fold_id = {s: i % 5 for i, s in enumerate(uniq_s)}
        f_arr = np.array([fold_id[s] for s in G_sid])

        for hor_min, h_idx in [(30, 5), (60, 11), (120, 23)]:
            y = Y_map[hor_min]
            pred_persist = X_hist[:, -1]
            pred_uncond_0 = uncond_mgdl[:, h_idx]
            pred_pf_0_seeds = [pf_seed_preds[s][:, h_idx] for s in [42, 0, 1]]
            pred_pf_0_ens = pf_ens_mgdl[:, h_idx]

            # Calibrated 5-fold CV
            X_pf_feat = np.column_stack([X_hist, P_win, pf_ens_mgdl[:, [2, 5, 8, 11, 17, 23]], h_pf[:, :24]])
            pred_pf_cal = np.zeros_like(y)
            for fold in range(5):
                tr, te = f_arr != fold, f_arr == fold
                sc = StandardScaler().fit(X_pf_feat[tr])
                pred_pf_cal[te] = Ridge(alpha=80.0).fit(sc.transform(X_pf_feat[tr]), y[tr]).predict(sc.transform(X_pf_feat[te]))

            def rmse(p, sel=slice(None)):
                return round(float(np.sqrt(np.mean((p[sel] - y[sel]) ** 2))), 2)

            def mae(p, sel=slice(None)):
                return round(float(np.mean(np.abs(p[sel] - y[sel]))), 2)

            seed_rmses = [rmse(p) for p in pred_pf_0_seeds]
            za_0, zab_0 = clarke_zone_ab_pct(y, pred_pf_0_ens)
            za_c, zab_c = clarke_zone_ab_pct(y, pred_pf_cal)

            row = {
                "cohort": cohort,
                "horizon_min": hor_min,
                "n_windows": int(len(y)),
                "rmse_persistence": rmse(pred_persist),
                "rmse_unconditioned_zeroshot": rmse(pred_uncond_0),
                "rmse_profile_conditioned_zeroshot_mean3seeds": round(float(np.mean(seed_rmses)), 2),
                "rmse_profile_conditioned_zeroshot_sd3seeds": round(float(np.std(seed_rmses)), 2),
                "rmse_profile_conditioned_zeroshot_ensemble": rmse(pred_pf_0_ens),
                "rmse_profile_conditioned_calibrated": rmse(pred_pf_cal),
                "mae_profile_conditioned_calibrated": mae(pred_pf_cal),
                "swing_rmse_persistence": rmse(pred_persist, Swing),
                "swing_rmse_unconditioned_zeroshot": rmse(pred_uncond_0, Swing),
                "swing_rmse_profile_zeroshot_ensemble": rmse(pred_pf_0_ens, Swing),
                "swing_rmse_profile_calibrated": rmse(pred_pf_cal, Swing),
                "clarke_zone_a_zeroshot_vs_cal": [za_0, za_c],
                "clarke_zone_ab_zeroshot_vs_cal": [zab_0, zab_c],
            }
            results.append(row)
            print(f"  [{cohort:8s} +{hor_min:3d}m] Zero-Shot RMSE: uncond={row['rmse_unconditioned_zeroshot']:5.2f} -> "
                  f"profile_cond={row['rmse_profile_conditioned_zeroshot_ensemble']:5.2f} "
                  f"(3-seed: {row['rmse_profile_conditioned_zeroshot_mean3seeds']:.2f}+/-{row['rmse_profile_conditioned_zeroshot_sd3seeds']:.2f}) "
                  f"| Calibrated={row['rmse_profile_conditioned_calibrated']:5.2f} (MAE={row['mae_profile_conditioned_calibrated']:5.2f}) "
                  f"| Swing RMSE: persist={row['swing_rmse_persistence']:5.2f} -> uncond={row['swing_rmse_unconditioned_zeroshot']:5.2f} -> "
                  f"profile_0shot={row['swing_rmse_profile_zeroshot_ensemble']:5.2f} / cal={row['swing_rmse_profile_calibrated']:5.2f} "
                  f"| Clarke A+B={zab_c:.1f}%", flush=True)

    out_path = ROOT / "research" / "figures" / "profile_conditioned_forecaster_oct23.json"
    out_path.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
